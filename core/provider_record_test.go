package core

import (
	"encoding/json"
	"reflect"
	"testing"
	"time"
)

func TestProviderRecordIsNotSerialized(t *testing.T) {
	now := time.Date(2026, 12, 13, 10, 0, 0, 0, time.UTC)
	sent := ModelResponse{
		Parts:        []ModelResponsePart{TextPart{Content: "hi"}},
		Usage:        Usage{InputTokens: 10, OutputTokens: 5},
		ModelName:    "test-model",
		FinishReason: FinishReasonStop,
		Timestamp:    now,
		Provider: ProviderRecord{
			ResponseID: "gen-1",
			ModelName:  "anthropic/claude-sonnet-4",
			Usage:      json.RawMessage(`{"prompt_tokens":10,"cost":0.000123}`),
		},
	}

	encoded, err := EncodeMessages([]ModelMessage{sent})
	if err != nil {
		t.Fatalf("EncodeMessages: %v", err)
	}
	decoded, err := DecodeMessages(encoded)
	if err != nil {
		t.Fatalf("DecodeMessages: %v", err)
	}
	if len(decoded) != 1 {
		t.Fatalf("decoded %d messages, want 1", len(decoded))
	}
	got, ok := decoded[0].(ModelResponse)
	if !ok {
		t.Fatalf("decoded message is %T, want ModelResponse", decoded[0])
	}

	if !reflect.DeepEqual(got.Provider, ProviderRecord{}) {
		t.Fatalf("Provider = %+v after a round trip, want it dropped", got.Provider)
	}
	want := sent
	want.Provider = ProviderRecord{}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("round trip = %+v, want %+v", got, want)
	}
}
