package openai

import (
	"errors"
	"io"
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
