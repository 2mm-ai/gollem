package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/fugue-labs/gollem/core"
)

// drainStream reads a stream to its end and returns the error that ended it.
func drainStream(t *testing.T, stream core.StreamedResponse) error {
	t.Helper()
	for {
		if _, err := stream.Next(); err != nil {
			return err
		}
	}
}

const chatUsageWithCost = `{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,` +
	`"prompt_tokens_details":{"cached_tokens":40,"cache_write_tokens":30},` +
	`"completion_tokens_details":{"reasoning_tokens":5},` +
	`"cost":0.000123,"is_byok":false,` +
	`"cost_details":{"upstream_inference_cost":null,"upstream_inference_prompt_cost":0.0001,"upstream_inference_completions_cost":0.000023}}`

func TestChatStreamKeepsTheProvidersRecord(t *testing.T) {
	sse := `data: {"id":"gen-1","object":"chat.completion.chunk","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"}}]}

data: {"id":"gen-1","object":"chat.completion.chunk","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"gen-1","object":"chat.completion.chunk","model":"anthropic/claude-sonnet-4","choices":[],"usage":` + chatUsageWithCost + `}

data: [DONE]

`
	stream := newStreamedResponse(io.NopCloser(strings.NewReader(sse)), "requested-model")
	if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want io.EOF", err)
	}

	resp := stream.Response()
	if resp.Provider.ResponseID != "gen-1" {
		t.Errorf("Provider.ResponseID = %q, want gen-1", resp.Provider.ResponseID)
	}
	if resp.Provider.ModelName != "anthropic/claude-sonnet-4" {
		t.Errorf("Provider.ModelName = %q, want anthropic/claude-sonnet-4", resp.Provider.ModelName)
	}
	if string(resp.Provider.Usage) != chatUsageWithCost {
		t.Errorf("Provider.Usage = %s, want %s", resp.Provider.Usage, chatUsageWithCost)
	}
	if resp.Usage.CacheWriteTokens != 30 {
		t.Errorf("Usage.CacheWriteTokens = %d, want 30", resp.Usage.CacheWriteTokens)
	}
}

func TestChatStreamProviderModelIsOnlyWhatTheProviderSent(t *testing.T) {
	sse := `data: {"id":"gen-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"}}]}

data: {"id":"gen-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

`
	p := New(WithModel("gpt-4o"))
	stream := newBoundStreamedResponse(io.NopCloser(strings.NewReader(sse)), p.model, p.resolveResponseModel, nil)
	if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want io.EOF", err)
	}

	resp := stream.Response()
	if resp.ModelName != "gpt-4o" {
		t.Errorf("ModelName = %q, want the requested gpt-4o", resp.ModelName)
	}
	if resp.Provider.ModelName != "" {
		t.Errorf("Provider.ModelName = %q, want empty: the provider named no model", resp.Provider.ModelName)
	}
}

func TestChatStreamThatBreaksKeepsTheIdItSaw(t *testing.T) {
	body := io.NopCloser(&errAfterDataReader{
		data: []byte(`data: {"id":"gen-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"}}]}` + "\n\n"),
		err:  errors.New("stream error: connection reset by peer"),
	})
	stream := newStreamedResponse(body, "requested-model")
	err := drainStream(t, stream)
	if err == nil || errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want a read error", err)
	}

	resp := stream.Response()
	if resp.Provider.ResponseID != "gen-1" {
		t.Errorf("Provider.ResponseID = %q, want gen-1", resp.Provider.ResponseID)
	}
	if resp.Provider.Usage != nil {
		t.Errorf("Provider.Usage = %s, want nil: no usage object arrived", resp.Provider.Usage)
	}
}

func TestChatStreamErrorChunkKeepsItsUsage(t *testing.T) {
	const errorUsage = `{"prompt_tokens":50,"completion_tokens":7,"total_tokens":57,"cost":0.00009}`
	sse := `data: {"id":"gen-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"}}],"usage":{"prompt_tokens":50,"completion_tokens":1,"total_tokens":51}}

data: {"id":"gen-1","object":"chat.completion.chunk","choices":[],"usage":` + errorUsage + `,"error":{"message":"upstream overloaded","type":"server_error"}}

`
	stream := newStreamedResponse(io.NopCloser(strings.NewReader(sse)), "requested-model")
	err := drainStream(t, stream)
	if err == nil || errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want the error chunk's error", err)
	}

	want := core.Usage{InputTokens: 50, OutputTokens: 7}
	if got := stream.Usage(); got.InputTokens != want.InputTokens || got.OutputTokens != want.OutputTokens {
		t.Errorf("Usage() = %+v, want the error chunk's %+v", got, want)
	}
	if got := stream.Response().Provider.Usage; string(got) != errorUsage {
		t.Errorf("Provider.Usage = %s, want the error chunk's %s", got, errorUsage)
	}
}

const responsesUsageWithCost = `{"input_tokens":100,"input_tokens_details":{"cached_tokens":40,"cache_write_tokens":30},` +
	`"output_tokens":20,"output_tokens_details":{"reasoning_tokens":5},"total_tokens":120,` +
	`"cost":0.000123,"cost_details":{"upstream_inference_cost":null}}`

func TestResponsesStreamKeepsTheProvidersRecord(t *testing.T) {
	sse := `data: {"type":"response.created","response":{"id":"resp-1","model":"gpt-5.1-codex","status":"in_progress","output":[]}}

data: {"type":"response.output_text.delta","delta":"Hi"}

data: {"type":"response.output_text.delta","delta":" there"}

data: {"type":"response.completed","response":{"id":"resp-1","model":"gpt-5.1-codex","status":"completed","output":[],"usage":` + responsesUsageWithCost + `}}

data: [DONE]

`
	stream := newResponsesStreamedResponse(io.NopCloser(strings.NewReader(sse)), "requested-model")
	if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want io.EOF", err)
	}

	got := stream.Response().Provider
	if got.ResponseID != "resp-1" {
		t.Errorf("Provider.ResponseID = %q, want resp-1", got.ResponseID)
	}
	if got.ModelName != "gpt-5.1-codex" {
		t.Errorf("Provider.ModelName = %q, want gpt-5.1-codex", got.ModelName)
	}
	if string(got.Usage) != responsesUsageWithCost {
		t.Errorf("Provider.Usage = %s, want %s", got.Usage, responsesUsageWithCost)
	}
}

func TestResponsesStreamFailedEventUsageIsRead(t *testing.T) {
	const failedUsage = `{"input_tokens":80,"output_tokens":12,"total_tokens":92,"cost":0.00005}`
	sse := `data: {"type":"response.output_text.delta","delta":"partial"}

data: {"type":"response.failed","response":{"id":"resp-2","model":"gpt-5.1-codex","status":"failed","error":{"code":"server_error","message":"upstream failed"},"usage":` + failedUsage + `}}

`
	stream := newResponsesStreamedResponse(io.NopCloser(strings.NewReader(sse)), "requested-model")
	err := drainStream(t, stream)
	if err == nil || errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want the failed response's error", err)
	}

	resp := stream.Response()
	if resp.Usage.InputTokens != 80 || resp.Usage.OutputTokens != 12 {
		t.Errorf("Usage = %+v, want input 80 and output 12", resp.Usage)
	}
	if string(resp.Provider.Usage) != failedUsage {
		t.Errorf("Provider.Usage = %s, want %s", resp.Provider.Usage, failedUsage)
	}
	if resp.Provider.ResponseID != "resp-2" {
		t.Errorf("Provider.ResponseID = %q, want resp-2", resp.Provider.ResponseID)
	}
}

func TestResponsesStreamIncompleteKeepsTheRecord(t *testing.T) {
	const incompleteUsage = `{"input_tokens":60,"output_tokens":256,"total_tokens":316,"cost":0.0002}`
	sse := `data: {"type":"response.output_text.delta","delta":"cut short"}

data: {"type":"response.incomplete","response":{"id":"resp-3","model":"gpt-5.1-codex","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[],"usage":` + incompleteUsage + `}}

data: [DONE]

`
	stream := newResponsesStreamedResponse(io.NopCloser(strings.NewReader(sse)), "requested-model")
	if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want io.EOF", err)
	}

	got := stream.Response().Provider
	if got.ResponseID != "resp-3" {
		t.Errorf("Provider.ResponseID = %q, want resp-3", got.ResponseID)
	}
	if got.ModelName != "gpt-5.1-codex" {
		t.Errorf("Provider.ModelName = %q, want gpt-5.1-codex", got.ModelName)
	}
	if string(got.Usage) != incompleteUsage {
		t.Errorf("Provider.Usage = %s, want %s", got.Usage, incompleteUsage)
	}
}

func TestResponsesStreamCutAfterCreatedKeepsTheId(t *testing.T) {
	body := io.NopCloser(&errAfterDataReader{
		data: []byte(`data: {"type":"response.created","response":{"id":"resp-4","model":"gpt-5.1-codex","status":"in_progress","output":[]}}` + "\n\n"),
		err:  errors.New("stream error: connection reset by peer"),
	})
	stream := newResponsesStreamedResponse(body, "requested-model")
	err := drainStream(t, stream)
	if err == nil || errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want a read error", err)
	}

	got := stream.Response().Provider
	if got.ResponseID != "resp-4" {
		t.Errorf("Provider.ResponseID = %q, want resp-4", got.ResponseID)
	}
	if got.ModelName != "gpt-5.1-codex" {
		t.Errorf("Provider.ModelName = %q, want gpt-5.1-codex", got.ModelName)
	}
	if got.Usage != nil {
		t.Errorf("Provider.Usage = %s, want nil: no usage object arrived", got.Usage)
	}
}

func TestTheRecordNamesTheAPIItsUsageCameIn(t *testing.T) {
	chat := newStreamedResponse(io.NopCloser(strings.NewReader(
		`data: {"id":"gen-1","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1}}`+"\n\ndata: [DONE]\n\n")), "m")
	if err := drainStream(t, chat); !errors.Is(err, io.EOF) {
		t.Fatalf("chat stream ended with %v, want io.EOF", err)
	}
	if got := chat.Response().Provider.API; got != core.ProviderAPIChatCompletions {
		t.Errorf("chat Provider.API = %q, want %q", got, core.ProviderAPIChatCompletions)
	}

	responses := newResponsesStreamedResponse(io.NopCloser(strings.NewReader(
		`data: {"type":"response.completed","response":{"id":"resp_1","output":[],"usage":{"input_tokens":1}}}`+"\n\ndata: [DONE]\n\n")), "m")
	if err := drainStream(t, responses); !errors.Is(err, io.EOF) {
		t.Fatalf("responses stream ended with %v, want io.EOF", err)
	}
	if got := responses.Response().Provider.API; got != core.ProviderAPIResponses {
		t.Errorf("responses Provider.API = %q, want %q", got, core.ProviderAPIResponses)
	}
}

func TestChatChunkWithACountTooLargeKeepsItsRecord(t *testing.T) {
	const badUsage = `{"prompt_tokens":9223372036854775808,"completion_tokens":5,"cost":0.001}`
	sse := `data: {"id":"gen-1","model":"provider/model-a","choices":[],"usage":` + badUsage + `,"error":{"message":"upstream failed","type":"server_error"}}

`
	stream := newStreamedResponse(io.NopCloser(strings.NewReader(sse)), "requested-model")
	err := drainStream(t, stream)
	var protocolErr *core.StreamProtocolError
	if !errors.As(err, &protocolErr) {
		t.Fatalf("stream ended with %v, want the protocol error it gives today", err)
	}

	want := core.ProviderRecord{
		ResponseID: "gen-1",
		ModelName:  "provider/model-a",
		Usage:      json.RawMessage(badUsage),
		API:        core.ProviderAPIChatCompletions,
	}
	if got := stream.Response().Provider; !reflect.DeepEqual(got, want) {
		t.Errorf("Provider = %+v, want %+v", got, want)
	}
}

func TestChatChunkWithACacheWriteTooLargeIsStillRead(t *testing.T) {
	const usage = `{"prompt_tokens":5,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":2,"cache_write_tokens":9223372036854775808}}`
	sse := `data: {"id":"gen-1","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":` + usage + `}

data: [DONE]

`
	stream := newStreamedResponse(io.NopCloser(strings.NewReader(sse)), "requested-model")
	if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want io.EOF", err)
	}

	resp := stream.Response()
	if text := resp.TextContent(); text != "ok" {
		t.Errorf("text = %q, want ok", text)
	}
	want := core.Usage{InputTokens: 5, OutputTokens: 1, CacheReadTokens: 2}
	if !reflect.DeepEqual(resp.Usage, want) {
		t.Errorf("Usage = %+v, want %+v: a cache write that does not fit is absent", resp.Usage, want)
	}
	if string(resp.Provider.Usage) != usage {
		t.Errorf("Provider.Usage = %s, want %s", resp.Provider.Usage, usage)
	}
}

// bodyTransport answers every request in memory with one status and body.
type bodyTransport struct {
	status      int
	contentType string
	body        string
}

func (rt bodyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return &http.Response{
		StatusCode: rt.status,
		Header:     http.Header{"Content-Type": {rt.contentType}},
		Body:       io.NopCloser(strings.NewReader(rt.body)),
		Request:    req,
	}, nil
}

// providerAnswering returns a provider whose every request gets rt's answer.
func providerAnswering(rt http.RoundTripper, useResponses bool) *Provider {
	p := New(WithModel("gpt-4o"), WithAPIKey("test-key"), WithBaseURL("http://provider.invalid"),
		WithHTTPClient(&http.Client{Transport: rt}))
	p.useResponses = useResponses
	return p
}

var hiMessages = []core.ModelMessage{
	core.ModelRequest{Parts: []core.ModelRequestPart{core.UserPromptPart{Content: "hi"}}},
}

// The usage objects below are spaced and written as no encoder writes them,
// so a record re-encoded from the typed struct cannot equal them.
const (
	wholeChatUsage      = `{"prompt_tokens": 7, "completion_tokens": 2, "cost": 0.230}`
	wholeResponsesUsage = `{"input_tokens": 7, "output_tokens": 2, "cost": 0.230}`
	wholeChatBody       = `{"id":"gen-1","model":"provider/model-a","choices":[{"index":0,"message":{"role":"assistant","content":"hey"},"finish_reason":"stop"}],"usage":` + wholeChatUsage + `}`
	wholeResponsesBody  = `{"id":"resp_1","model":"provider/model-a","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hey"}]}],"usage":` + wholeResponsesUsage + `}`
)

func TestACompleteJSONResponseCarriesTheRecord(t *testing.T) {
	chatRecord := core.ProviderRecord{ResponseID: "gen-1", ModelName: "provider/model-a",
		Usage: json.RawMessage(wholeChatUsage), API: core.ProviderAPIChatCompletions}
	responsesRecord := core.ProviderRecord{ResponseID: "resp_1", ModelName: "provider/model-a",
		Usage: json.RawMessage(wholeResponsesUsage), API: core.ProviderAPIResponses}

	cases := []struct {
		name         string
		useResponses bool
		stream       bool
		body         string
		want         core.ProviderRecord
	}{
		{name: "chat completions request", body: wholeChatBody, want: chatRecord},
		{name: "responses request", useResponses: true, body: wholeResponsesBody, want: responsesRecord},
		{name: "responses stream answered with JSON", useResponses: true, stream: true, body: wholeResponsesBody, want: responsesRecord},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := providerAnswering(bodyTransport{status: http.StatusOK, contentType: "application/json", body: tc.body}, tc.useResponses)
			var resp *core.ModelResponse
			if tc.stream {
				stream, err := p.RequestStream(context.Background(), hiMessages, nil, nil)
				if err != nil {
					t.Fatalf("RequestStream: %v", err)
				}
				defer stream.Close()
				if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
					t.Fatalf("stream ended with %v, want io.EOF", err)
				}
				resp = stream.Response()
			} else {
				var err error
				if resp, err = p.Request(context.Background(), hiMessages, nil, nil); err != nil {
					t.Fatalf("Request: %v", err)
				}
			}
			if resp.TextContent() != "hey" || resp.Usage.InputTokens != 7 {
				t.Fatalf("response = %+v, want text hey and input 7", resp)
			}
			if !reflect.DeepEqual(resp.Provider, tc.want) {
				t.Errorf("Provider = %+v (usage %s), want %+v (usage %s)", resp.Provider, resp.Provider.Usage, tc.want, tc.want.Usage)
			}
		})
	}
}

func TestResponsesStreamCutAfterAnEarlyEventKeepsItsId(t *testing.T) {
	for _, eventType := range []string{"response.queued", "response.in_progress"} {
		t.Run(eventType, func(t *testing.T) {
			body := io.NopCloser(&errAfterDataReader{
				data: []byte(`data: {"type":"` + eventType + `","response":{"id":"resp_1","model":"provider/model-a","status":"queued","output":[]}}` + "\n\n"),
				err:  errors.New("stream error: connection reset by peer"),
			})
			stream := newResponsesStreamedResponse(body, "requested-model")
			err := drainStream(t, stream)
			if err == nil || errors.Is(err, io.EOF) {
				t.Fatalf("stream ended with %v, want a read error", err)
			}

			want := core.ProviderRecord{ResponseID: "resp_1", ModelName: "provider/model-a", API: core.ProviderAPIResponses}
			if got := stream.Response().Provider; !reflect.DeepEqual(got, want) {
				t.Errorf("Provider = %+v, want %+v", got, want)
			}
		})
	}
}

// queueTransport answers each request in memory with the next streamed body.
type queueTransport struct {
	bodies []string
}

func (rt *queueTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	body := rt.bodies[0]
	rt.bodies = rt.bodies[1:]
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(body)),
		Request:    req,
	}, nil
}

func TestTwoInterleavedStreamsOfOneProviderKeepTheirOwnRecords(t *testing.T) {
	chatBody := func(id, usage string) string {
		return `data: {"id":"` + id + `","model":"provider/model-` + id + `","choices":[{"index":0,"delta":{"content":"Hi"}}]}` + "\n\n" +
			`data: {"id":"` + id + `","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":` + usage + `}` + "\n\n" +
			"data: [DONE]\n\n"
	}
	responsesBody := func(id, usage string) string {
		return `data: {"type":"response.created","response":{"id":"` + id + `","model":"provider/model-` + id + `","output":[]}}` + "\n\n" +
			`data: {"type":"response.output_text.delta","delta":"Hi"}` + "\n\n" +
			`data: {"type":"response.completed","response":{"id":"` + id + `","model":"provider/model-` + id + `","output":[],"usage":` + usage + `}}` + "\n\n" +
			"data: [DONE]\n\n"
	}
	cases := []struct {
		name         string
		useResponses bool
		body         func(id, usage string) string
		api          string
	}{
		{name: "chat completions", body: chatBody, api: core.ProviderAPIChatCompletions},
		{name: "responses", useResponses: true, body: responsesBody, api: core.ProviderAPIResponses},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const usageA, usageB = `{"tokens":1}`, `{"tokens":2}`
			p := providerAnswering(&queueTransport{bodies: []string{tc.body("a", usageA), tc.body("b", usageB)}}, tc.useResponses)
			a, err := p.RequestStream(context.Background(), hiMessages, nil, nil)
			if err != nil {
				t.Fatalf("RequestStream a: %v", err)
			}
			defer a.Close()
			b, err := p.RequestStream(context.Background(), hiMessages, nil, nil)
			if err != nil {
				t.Fatalf("RequestStream b: %v", err)
			}
			defer b.Close()

			var errA, errB error
			for errA == nil || errB == nil {
				if errA == nil {
					_, errA = a.Next()
				}
				if errB == nil {
					_, errB = b.Next()
				}
			}
			if !errors.Is(errA, io.EOF) || !errors.Is(errB, io.EOF) {
				t.Fatalf("streams ended with %v and %v, want io.EOF", errA, errB)
			}

			for _, s := range []struct {
				stream core.StreamedResponse
				id     string
				usage  string
			}{{a, "a", usageA}, {b, "b", usageB}} {
				want := core.ProviderRecord{ResponseID: s.id, ModelName: "provider/model-" + s.id, Usage: json.RawMessage(s.usage), API: tc.api}
				if got := s.stream.Response().Provider; !reflect.DeepEqual(got, want) {
					t.Errorf("stream %s Provider = %+v (usage %s), want %+v (usage %s)", s.id, got, got.Usage, want, want.Usage)
				}
			}
		})
	}
}

func TestAFailedOpenCarriesTheRecordItsBodySent(t *testing.T) {
	const errorUsage = `{"prompt_tokens": 4, "cost": 0.5}`
	recordBody := `{"id":"gen-1","model":"m","usage":` + errorUsage + `,"error":{"message":"upstream overloaded","type":"server_error"}}`
	cases := []struct {
		name         string
		useResponses bool
		stream       bool
		body         string
		want         core.ProviderRecord
	}{
		{name: "chat completions stream", stream: true, body: recordBody,
			want: core.ProviderRecord{ResponseID: "gen-1", ModelName: "m", Usage: json.RawMessage(errorUsage), API: core.ProviderAPIChatCompletions}},
		{name: "chat completions request", body: recordBody,
			want: core.ProviderRecord{ResponseID: "gen-1", ModelName: "m", Usage: json.RawMessage(errorUsage), API: core.ProviderAPIChatCompletions}},
		{name: "responses stream", useResponses: true, stream: true, body: recordBody,
			want: core.ProviderRecord{ResponseID: "gen-1", ModelName: "m", Usage: json.RawMessage(errorUsage), API: core.ProviderAPIResponses}},
		{name: "responses request", useResponses: true, body: recordBody,
			want: core.ProviderRecord{ResponseID: "gen-1", ModelName: "m", Usage: json.RawMessage(errorUsage), API: core.ProviderAPIResponses}},
		{name: "a body that is not JSON", stream: true, body: "upstream unavailable"},
		{name: "JSON with none of the three", stream: true, body: `{"error":{"message":"upstream overloaded","type":"server_error"}}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := providerAnswering(bodyTransport{status: http.StatusServiceUnavailable, contentType: "application/json", body: tc.body}, tc.useResponses)
			var err error
			if tc.stream {
				_, err = p.RequestStream(context.Background(), hiMessages, nil, nil)
			} else {
				_, err = p.Request(context.Background(), hiMessages, nil, nil)
			}
			var httpErr *core.ModelHTTPError
			if !errors.As(err, &httpErr) {
				t.Fatalf("error = %v, want a *core.ModelHTTPError", err)
			}
			if httpErr.StatusCode != http.StatusServiceUnavailable || httpErr.Body != classifyProviderError(tc.body) {
				t.Errorf("status %d body %q, want 503 and the body's classification", httpErr.StatusCode, httpErr.Body)
			}
			if !reflect.DeepEqual(httpErr.Provider, tc.want) {
				t.Errorf("Provider = %+v (usage %s), want %+v (usage %s)", httpErr.Provider, httpErr.Provider.Usage, tc.want, tc.want.Usage)
			}
		})
	}
}

func TestAnErrorBodyCutAtTheCapKeepsTheRecordReadBeforeTheCut(t *testing.T) {
	const errorUsage = `{"prompt_tokens": 4, "cost": 0.5}`
	longDetail := strings.Repeat("x", maxProviderErrorBodyBytes)
	cases := []struct {
		name string
		body string
		want core.ProviderRecord
	}{
		{name: "the three before a detail that is cut",
			body: `{"id":"gen-1","model":"m","usage":` + errorUsage + `,"error":{"message":"upstream overloaded","detail":"` + longDetail + `"}}`,
			want: core.ProviderRecord{ResponseID: "gen-1", ModelName: "m", Usage: json.RawMessage(errorUsage), API: core.ProviderAPIChatCompletions}},
		{name: "usage after the cut",
			body: `{"id":"gen-1","error":{"message":"upstream overloaded","detail":"` + longDetail + `"},"usage":` + errorUsage + `}`,
			want: core.ProviderRecord{ResponseID: "gen-1", API: core.ProviderAPIChatCompletions}},
		{name: "a complete body",
			body: `{"id":"gen-1","model":"m","usage":` + errorUsage + `,"error":{"message":"upstream overloaded"}}`,
			want: core.ProviderRecord{ResponseID: "gen-1", ModelName: "m", Usage: json.RawMessage(errorUsage), API: core.ProviderAPIChatCompletions}},
		{name: "a cut body that is not an object", body: `["gen-1","` + longDetail + `"]`},
		{name: "a body that is not an object", body: `"gen-1"`},
		{name: "an empty body", body: ``},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			classification, record := readProviderErrorRecord(strings.NewReader(tc.body), chatCompletionsEndpoint)
			if want := readProviderErrorClassification(strings.NewReader(tc.body)); classification != want {
				t.Errorf("classification = %q, want %q", classification, want)
			}
			if !reflect.DeepEqual(record, tc.want) {
				t.Errorf("record = %+v (usage %s), want %+v (usage %s)", record, record.Usage, tc.want, tc.want.Usage)
			}
		})
	}

	t.Run("through a failed open", func(t *testing.T) {
		body := cases[0].body
		p := providerAnswering(bodyTransport{status: http.StatusServiceUnavailable, contentType: "application/json", body: body}, false)
		_, err := p.RequestStream(context.Background(), hiMessages, nil, nil)
		var httpErr *core.ModelHTTPError
		if !errors.As(err, &httpErr) {
			t.Fatalf("error = %v, want a *core.ModelHTTPError", err)
		}
		if !strings.HasSuffix(httpErr.Body, ",response_too_large") {
			t.Errorf("Body = %q, want the classification of a body over the cap", httpErr.Body)
		}
		if !reflect.DeepEqual(httpErr.Provider, cases[0].want) {
			t.Errorf("Provider = %+v (usage %s), want %+v", httpErr.Provider, httpErr.Provider.Usage, cases[0].want)
		}
	})
}

func TestANonStreamedChatGPTAuthResponsesCallCarriesTheRecord(t *testing.T) {
	const usage = `{"input_tokens": 7, "cost": 0.230}`
	sse := `data: {"type":"response.created","response":{"id":"resp_1","model":"provider/model-a","status":"in_progress","output":[]}}` + "\n\n" +
		`data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hey"}]}}` + "\n\n" +
		`data: {"type":"response.completed","response":{"id":"resp_1","model":"provider/model-a","status":"completed","output":[],"usage":` + usage + `}}` + "\n\n" +
		"data: [DONE]\n\n"
	p := New(WithChatGPTAuth("test-token", "test-account"), WithModel("gpt-4o"),
		WithBaseURL("http://provider.invalid/chatgpt.com"),
		WithHTTPClient(&http.Client{Transport: bodyTransport{status: http.StatusOK, contentType: "text/event-stream", body: sse}}))
	p.useResponses = true

	resp, err := p.Request(context.Background(), hiMessages, nil, nil)
	if err != nil {
		t.Fatalf("Request: %v", err)
	}
	if resp.TextContent() != "hey" || resp.Usage.InputTokens != 7 {
		t.Errorf("text %q input %d, want hey and 7", resp.TextContent(), resp.Usage.InputTokens)
	}
	want := core.ProviderRecord{ResponseID: "resp_1", ModelName: "provider/model-a", Usage: json.RawMessage(usage), API: core.ProviderAPIResponses}
	if !reflect.DeepEqual(resp.Provider, want) {
		t.Errorf("Provider = %+v (usage %s), want %+v (usage %s)", resp.Provider, resp.Provider.Usage, want, want.Usage)
	}

	// The streamed call reads the same events into the same record.
	stream, err := p.RequestStream(context.Background(), hiMessages, nil, nil)
	if err != nil {
		t.Fatalf("RequestStream: %v", err)
	}
	if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want io.EOF", err)
	}
	if got := stream.Response().Provider; !reflect.DeepEqual(got, resp.Provider) {
		t.Errorf("streamed Provider = %+v, non-streamed %+v", got, resp.Provider)
	}
}
