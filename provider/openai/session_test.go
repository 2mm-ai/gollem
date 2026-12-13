package openai

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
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

// streamSessionHeader sends one streamed request with ctx and returns the
// X-Session-Id header the server received and whether it was present.
func streamSessionHeader(t *testing.T, ctx context.Context, tc sessionHeaderCase) (string, bool) {
	t.Helper()
	type seen struct {
		value   string
		present bool
	}
	got := make(chan seen, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		values, present := r.Header[http.CanonicalHeaderKey("X-Session-Id")]
		value := ""
		if present {
			value = values[0]
		}
		got <- seen{value: value, present: present}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, tc.body)
	}))
	defer ts.Close()

	p := New(WithModel("gpt-4o"), WithAPIKey("test-key"), WithBaseURL(ts.URL))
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
	s := <-got
	return s.value, s.present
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
