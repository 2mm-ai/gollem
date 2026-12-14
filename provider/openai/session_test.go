package openai

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/fugue-labs/gollem/core"
)

const (
	chatStreamBody = "data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"

	responsesStreamBody = "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-1\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\ndata: [DONE]\n\n"
)

// sessionHeaderCase is one endpoint a streamed request can go to.
type sessionHeaderCase struct {
	name         string
	useResponses bool
	body         string
}

var sessionHeaderCases = []sessionHeaderCase{
	{name: "chat completions", useResponses: false, body: chatStreamBody},
	{name: "responses", useResponses: true, body: responsesStreamBody},
}

// recordingTransport answers every request in memory with one streamed body
// and keeps the last request's headers.
type recordingTransport struct {
	body   string
	header http.Header
}

func (rt *recordingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	rt.header = req.Header.Clone()
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(rt.body)),
		Request:    req,
	}, nil
}

// streamSessionHeader sends one streamed request with ctx from the provider
// opts build and returns the X-Session-Id header it carried and whether it
// was present.
func streamSessionHeader(t *testing.T, ctx context.Context, tc sessionHeaderCase, opts ...Option) (string, bool) {
	t.Helper()
	rt := &recordingTransport{body: tc.body}
	opts = append([]Option{WithModel("gpt-4o"), WithAPIKey("test-key"), WithBaseURL("http://provider.invalid")}, opts...)
	opts = append(opts, WithHTTPClient(&http.Client{Transport: rt}))
	p := New(opts...)
	p.useResponses = tc.useResponses
	stream, err := p.RequestStream(ctx, []core.ModelMessage{
		core.ModelRequest{Parts: []core.ModelRequestPart{core.UserPromptPart{Content: "hi"}}},
	}, nil, nil)
	if err != nil {
		t.Fatalf("RequestStream: %v", err)
	}
	defer stream.Close()
	if err := drainStream(t, stream); !errors.Is(err, io.EOF) {
		t.Fatalf("stream ended with %v, want io.EOF", err)
	}
	values, present := rt.header[http.CanonicalHeaderKey("X-Session-Id")]
	value := ""
	if present {
		value = values[0]
	}
	return value, present
}

func TestSessionIDIsSentAsAHeader(t *testing.T) {
	for _, tc := range sessionHeaderCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := ContextWithSessionID(context.Background(), "turn-42")
			value, present := streamSessionHeader(t, ctx, tc)
			if !present || value != "turn-42" {
				t.Fatalf("X-Session-Id = %q (present %v), want turn-42", value, present)
			}
		})
	}
}

func TestNoSessionIDSendsNoHeader(t *testing.T) {
	contexts := []struct {
		name string
		ctx  context.Context
	}{
		{name: "no session id", ctx: context.Background()},
		{name: "empty session id", ctx: ContextWithSessionID(context.Background(), "")},
	}
	for _, tc := range sessionHeaderCases {
		for _, c := range contexts {
			t.Run(tc.name+"/"+c.name, func(t *testing.T) {
				if value, present := streamSessionHeader(t, c.ctx, tc); present {
					t.Fatalf("X-Session-Id = %q, want no header", value)
				}
			})
		}
	}
}

func TestAChatGPTAuthProviderSendsNoSessionHeader(t *testing.T) {
	ctx := ContextWithSessionID(context.Background(), "turn-42")
	tc := sessionHeaderCase{name: "responses", useResponses: true, body: responsesStreamBody}
	if value, present := streamSessionHeader(t, ctx, tc, WithChatGPTAuth("test-token", "acct-1")); present {
		t.Fatalf("X-Session-Id = %q on a ChatGPT-auth provider, want no header", value)
	}
	if value, present := streamSessionHeader(t, ctx, tc); !present || value != "turn-42" {
		t.Fatalf("X-Session-Id = %q (present %v) on an API-key provider, want turn-42", value, present)
	}
}
