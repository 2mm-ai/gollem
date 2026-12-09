package core

import (
	"context"
	"errors"
	"io"
	"reflect"
	"testing"
	"time"
)

// continueTimestamp is fixed so that histories compare with reflect.DeepEqual.
var continueTimestamp = time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)

func continueRequest(parts ...ModelRequestPart) ModelRequest {
	return ModelRequest{Parts: parts, Timestamp: continueTimestamp}
}

func continueResponse(parts ...ModelResponsePart) ModelResponse {
	reason := FinishReasonStop
	for _, p := range parts {
		if _, ok := p.(ToolCallPart); ok {
			reason = FinishReasonToolCall
		}
	}
	return ModelResponse{Parts: parts, FinishReason: reason, ModelName: "test-model", Timestamp: continueTimestamp}
}

func continueCall(id string) ToolCallPart {
	return ToolCallPart{ToolName: "lookup", ArgsJSON: `{"key":"k"}`, ToolCallID: id}
}

func continueReturn(id, content string) ToolReturnPart {
	return ToolReturnPart{ToolName: "lookup", Content: content, ToolCallID: id, Timestamp: continueTimestamp}
}

// continueSent is the first request of the run being resumed: what a normal
// run sent, system prompt and user prompt included.
func continueSent() ModelRequest {
	return continueRequest(
		SystemPromptPart{Content: "SYS", Timestamp: continueTimestamp},
		UserPromptPart{Content: "what is k?", Timestamp: continueTimestamp},
	)
}

// historyEndingInToolReturns is resume rule 4: the last saved step is the
// request of tool returns Gollem appended after a response with tool calls.
func historyEndingInToolReturns() []ModelMessage {
	return []ModelMessage{
		continueSent(),
		continueResponse(continueCall("call_1")),
		continueRequest(continueReturn("call_1", "41")),
	}
}

type continueShape struct {
	name    string
	history []ModelMessage
}

// continueShapesAccepted are the histories the spec's resume rules hand to
// WithContinue: rules 3 and 5 when the dropped response was the first, rule
// 4, rule 6 with recorded, cut-off and never-started calls, and a retry
// prompt as a call's result.
func continueShapesAccepted() []continueShape {
	return []continueShape{
		{"ends with the user's request", []ModelMessage{continueSent()}},
		{"ends with tool returns", historyEndingInToolReturns()},
		{"ends with one result per call of a batch", []ModelMessage{
			continueSent(),
			continueResponse(TextPart{Content: "checking"}, continueCall("call_a"), continueCall("call_b"), continueCall("call_c")),
			continueRequest(
				continueReturn("call_a", "recorded result"),
				continueReturn("call_b", "This call of `lookup` was cut off by a restart before it finished. It may or may not have taken effect. Check before calling it again."),
				continueReturn("call_c", "This call was not run, because the turn was interrupted before it started. Call it again if it is still needed."),
			),
		}},
		{"ends with a retry prompt for a call", []ModelMessage{
			continueSent(),
			continueResponse(continueCall("call_1")),
			continueRequest(RetryPromptPart{Content: "bad args", ToolName: "lookup", ToolCallID: "call_1", Timestamp: continueTimestamp}),
		}},
		{"ends after an earlier turn of the same run", []ModelMessage{
			continueSent(),
			continueResponse(continueCall("call_0")),
			continueRequest(continueReturn("call_0", "40")),
			continueResponse(continueCall("call_0")),
			continueRequest(continueReturn("call_0", "41")),
		}},
	}
}

// assertProviderShaped fails unless messages is a history a provider accepts:
// it ends with a request; no two responses are adjacent; and every response
// with tool calls is followed by one request holding exactly one result per
// call (a tool return or a retry prompt) and no result for another call.
func assertProviderShaped(t *testing.T, messages []ModelMessage) {
	t.Helper()
	if len(messages) == 0 {
		t.Fatal("history is empty")
	}
	if _, ok := messages[len(messages)-1].(ModelRequest); !ok {
		t.Fatalf("history ends with %T, want ModelRequest", messages[len(messages)-1])
	}
	for i, msg := range messages {
		resp, ok := msg.(ModelResponse)
		if !ok {
			continue
		}
		if i > 0 {
			if _, prevIsResp := messages[i-1].(ModelResponse); prevIsResp {
				t.Fatalf("messages %d and %d are both responses", i-1, i)
			}
		}
		calls := resp.ToolCalls()
		if len(calls) == 0 {
			continue
		}
		if i+1 >= len(messages) {
			t.Fatalf("response %d has tool calls and nothing after it", i)
		}
		next, ok := messages[i+1].(ModelRequest)
		if !ok {
			t.Fatalf("response %d has tool calls and is followed by %T", i, messages[i+1])
		}
		results := map[string]int{}
		for _, part := range next.Parts {
			switch p := part.(type) {
			case ToolReturnPart:
				results[p.ToolCallID]++
			case RetryPromptPart:
				if p.ToolCallID != "" {
					results[p.ToolCallID]++
				}
			}
		}
		for _, call := range calls {
			if results[call.ToolCallID] != 1 {
				t.Fatalf("call %s of response %d has %d results, want 1", call.ToolCallID, i, results[call.ToolCallID])
			}
			delete(results, call.ToolCallID)
		}
		if len(results) != 0 {
			t.Fatalf("request %d holds results for calls response %d did not make: %v", i+1, i, results)
		}
	}
}

// continueAgent builds an agent configured as a runtime would: a static and a
// dynamic system prompt and a tool. dynamicCalls counts the dynamic prompt's
// evaluations.
func continueAgent(model Model, dynamicCalls *int, opts ...AgentOption[string]) *Agent[string] {
	type lookupParams struct {
		Key string `json:"key"`
	}
	lookup := FuncTool[lookupParams]("lookup", "Looks a key up.", func(_ context.Context, _ lookupParams) (string, error) {
		return "42", nil
	})
	base := []AgentOption[string]{
		WithSystemPrompt[string]("SYS"),
		WithDynamicSystemPrompt[string](func(_ context.Context, _ *RunContext) (string, error) {
			*dynamicCalls++
			return "DYNAMIC", nil
		}),
		WithTools[string](lookup),
	}
	return NewAgent[string](model, append(base, opts...)...)
}

// continueEntry runs one entry point to its end and returns its result.
type continueEntry struct {
	name string
	run  func(ctx context.Context, a *Agent[string], prompt string, opts ...RunOption) (*RunResult[string], error)
}

func continueEntries() []continueEntry {
	return []continueEntry{
		{"Run", func(ctx context.Context, a *Agent[string], prompt string, opts ...RunOption) (*RunResult[string], error) {
			return a.Run(ctx, prompt, opts...)
		}},
		{"RunStream", func(ctx context.Context, a *Agent[string], prompt string, opts ...RunOption) (*RunResult[string], error) {
			stream, err := a.RunStream(ctx, prompt, opts...)
			if err != nil {
				return nil, err
			}
			defer stream.Close()
			return stream.Result()
		}},
		{"Iter", func(ctx context.Context, a *Agent[string], prompt string, opts ...RunOption) (*RunResult[string], error) {
			run := a.Iter(ctx, prompt, opts...)
			for {
				if _, err := run.Next(); err != nil {
					if errors.Is(err, io.EOF) {
						break
					}
					return nil, err
				}
				if run.Done() {
					break
				}
			}
			return run.Result()
		}},
	}
}

func TestContinue_RunSendsHistoryEndingInToolReturnsUnchanged(t *testing.T) {
	history := historyEndingInToolReturns()
	model := NewTestModel(TextResponse("done"))
	dynamicCalls := 0
	agent := continueAgent(model, &dynamicCalls)

	result, err := agent.Run(context.Background(), "", WithMessages(history...), WithContinue())
	if err != nil {
		t.Fatal(err)
	}
	if result.Output != "done" {
		t.Fatalf("output = %q, want done", result.Output)
	}
	calls := model.Calls()
	if len(calls) != 1 {
		t.Fatalf("model calls = %d, want 1", len(calls))
	}
	if !reflect.DeepEqual(calls[0].Messages, history) {
		t.Fatalf("model received %#v, want the history unchanged", calls[0].Messages)
	}
	if dynamicCalls != 0 {
		t.Fatalf("dynamic system prompt evaluated %d times, want 0", dynamicCalls)
	}
	if len(result.Messages) != len(history)+1 {
		t.Fatalf("result has %d messages, want the history plus the response", len(result.Messages))
	}
}

func TestContinue_RunStreamSendsHistoryEndingInToolReturnsUnchanged(t *testing.T) {
	history := historyEndingInToolReturns()
	model := NewTestModel(TextResponse("done"))
	dynamicCalls := 0
	agent := continueAgent(model, &dynamicCalls)

	stream, err := agent.RunStream(context.Background(), "", WithMessages(history...), WithContinue())
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	if !reflect.DeepEqual(stream.Messages(), history) {
		t.Fatalf("stream started from %#v, want the history unchanged", stream.Messages())
	}
	result, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	if result.Output != "done" {
		t.Fatalf("output = %q, want done", result.Output)
	}
	calls := model.Calls()
	if len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, history) {
		t.Fatalf("model calls = %#v, want one call with the history unchanged", calls)
	}
	if dynamicCalls != 0 {
		t.Fatalf("dynamic system prompt evaluated %d times, want 0", dynamicCalls)
	}
}

func TestContinue_AcceptsEveryShapeTheResumeRulesProduce(t *testing.T) {
	for _, shape := range continueShapesAccepted() {
		for _, entry := range continueEntries() {
			t.Run(shape.name+"/"+entry.name, func(t *testing.T) {
				model := NewTestModel(TextResponse("done"))
				dynamicCalls := 0
				agent := continueAgent(model, &dynamicCalls, WithHistoryProcessor[string](NormalizeHistory()))

				result, err := entry.run(context.Background(), agent, "", WithMessages(shape.history...), WithContinue())
				if err != nil {
					t.Fatal(err)
				}
				if result.Output != "done" {
					t.Fatalf("output = %q, want done", result.Output)
				}
				calls := model.Calls()
				if len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, shape.history) {
					t.Fatalf("model calls = %#v, want one call with the history unchanged", calls)
				}
				assertProviderShaped(t, calls[0].Messages)
				if dynamicCalls != 0 {
					t.Fatalf("dynamic system prompt evaluated %d times, want 0", dynamicCalls)
				}
			})
		}
	}
}

func TestContinue_GoesOnAsANormalRunAfterTheFirstRequest(t *testing.T) {
	for _, entry := range continueEntries() {
		t.Run(entry.name, func(t *testing.T) {
			history := []ModelMessage{continueSent()}
			model := NewTestModel(ToolCallResponseWithID("lookup", `{"key":"k"}`, "call_9"), TextResponse("done"))
			dynamicCalls := 0
			agent := continueAgent(model, &dynamicCalls)

			result, err := entry.run(context.Background(), agent, "", WithMessages(history...), WithContinue())
			if err != nil {
				t.Fatal(err)
			}
			if result.Output != "done" {
				t.Fatalf("output = %q, want done", result.Output)
			}
			calls := model.Calls()
			if len(calls) != 2 {
				t.Fatalf("model calls = %d, want 2", len(calls))
			}
			if !reflect.DeepEqual(calls[0].Messages, history) {
				t.Fatalf("first request = %#v, want the history unchanged", calls[0].Messages)
			}
			second := calls[1].Messages
			if len(second) != 3 || !reflect.DeepEqual(second[0], history[0]) {
				t.Fatalf("second request = %#v, want the history, the response and its tool returns", second)
			}
			ret, ok := second[2].(ModelRequest)
			if !ok || len(ret.Parts) != 1 {
				t.Fatalf("second request ends with %#v, want one tool return", second[2])
			}
			if tr, ok := ret.Parts[0].(ToolReturnPart); !ok || tr.ToolCallID != "call_9" {
				t.Fatalf("second request ends with %#v, want the return of call_9", ret.Parts[0])
			}
			for _, call := range calls {
				assertProviderShaped(t, call.Messages)
			}
		})
	}
}

// continueCountingHook fails the test on any hook it sees: a refused run fires
// none.
func continueCountingHook(t *testing.T) Hook {
	fired := func(name string) { t.Errorf("hook %s fired, want none", name) }
	return Hook{
		OnRunStart:            func(context.Context, *RunContext, string) { fired("OnRunStart") },
		OnRunEnd:              func(context.Context, *RunContext, []ModelMessage, error) { fired("OnRunEnd") },
		OnModelRequest:        func(context.Context, *RunContext, []ModelMessage) { fired("OnModelRequest") },
		OnModelResponse:       func(context.Context, *RunContext, *ModelResponse) { fired("OnModelResponse") },
		OnToolStart:           func(context.Context, *RunContext, string, string, string) { fired("OnToolStart") },
		OnToolEnd:             func(context.Context, *RunContext, string, string, string, error) { fired("OnToolEnd") },
		OnTurnStart:           func(context.Context, *RunContext, int) { fired("OnTurnStart") },
		OnTurnEnd:             func(context.Context, *RunContext, int, *ModelResponse) { fired("OnTurnEnd") },
		OnGuardrailEvaluated:  func(context.Context, *RunContext, string, bool, error) { fired("OnGuardrailEvaluated") },
		OnOutputValidation:    func(context.Context, *RunContext, bool, error) { fired("OnOutputValidation") },
		OnOutputRepair:        func(context.Context, *RunContext, bool, error) { fired("OnOutputRepair") },
		OnRunConditionChecked: func(context.Context, *RunContext, bool, string) { fired("OnRunConditionChecked") },
		OnContextCompaction:   func(context.Context, *RunContext, ContextCompactionStats) { fired("OnContextCompaction") },
	}
}

func TestContinue_RefusesAHistoryItCannotContinue(t *testing.T) {
	cases := []struct {
		name    string
		history []ModelMessage
		prompt  string
		opts    []RunOption
	}{
		{name: "no history"},
		{name: "ends with a final text response", history: []ModelMessage{continueSent(), continueResponse(TextPart{Content: "the answer"})}},
		{name: "ends with a response whose calls have no results", history: []ModelMessage{continueSent(), continueResponse(continueCall("call_1"))}},
		{name: "ends with an empty request", history: []ModelMessage{continueSent(), continueResponse(TextPart{Content: "x"}), continueRequest()}},
		{name: "given a prompt", history: historyEndingInToolReturns(), prompt: "continue"},
		{name: "given initial request parts", history: historyEndingInToolReturns(), opts: []RunOption{WithInitialRequestParts(UserPromptPart{Content: "more"})}},
	}
	for _, tc := range cases {
		for _, entry := range continueEntries() {
			t.Run(tc.name+"/"+entry.name, func(t *testing.T) {
				model := NewTestModel(TextResponse("done"))
				dynamicCalls := 0
				agent := continueAgent(model, &dynamicCalls,
					WithInputGuardrail[string]("pass", func(_ context.Context, prompt string) (string, error) { return prompt, nil }),
					WithHooks[string](continueCountingHook(t)))
				opts := append([]RunOption{WithMessages(tc.history...), WithContinue()}, tc.opts...)

				_, err := entry.run(context.Background(), agent, tc.prompt, opts...)
				if !errors.Is(err, ErrCannotContinue) {
					t.Fatalf("err = %v, want ErrCannotContinue", err)
				}
				if n := len(model.Calls()); n != 0 {
					t.Fatalf("model calls = %d, want 0", n)
				}
				if dynamicCalls != 0 {
					t.Fatalf("the dynamic prompt ran %d times, want 0", dynamicCalls)
				}
			})
		}
	}
}

func TestContinue_DoesNotPairToolCallsWithResults(t *testing.T) {
	// The option checks only the last message. A request that lacks a
	// result for one of the calls before it is sent as it is; giving every
	// call its result is the caller's work.
	history := []ModelMessage{
		continueSent(),
		continueResponse(continueCall("call_a"), continueCall("call_b")),
		continueRequest(continueReturn("call_a", "only a")),
	}
	model := NewTestModel(TextResponse("done"))
	dynamicCalls := 0
	agent := continueAgent(model, &dynamicCalls)

	if _, err := agent.Run(context.Background(), "", WithMessages(history...), WithContinue()); err != nil {
		t.Fatal(err)
	}
	calls := model.Calls()
	if len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, history) {
		t.Fatalf("model calls = %#v, want one call with the history unchanged", calls)
	}
}

func TestContinue_HooksSeeTheContinuedRun(t *testing.T) {
	for _, entry := range continueEntries() {
		t.Run(entry.name, func(t *testing.T) {
			history := historyEndingInToolReturns()
			model := NewTestModel(ToolCallResponseWithID("lookup", `{"key":"k"}`, "call_2"), TextResponse("done"))
			var (
				starts       []string
				turnStarts   []int
				turnEnds     []int
				firstRequest []ModelMessage
				responses    int
				toolStarts   []string
				toolEnds     []string
				turnOneTail  ModelMessage
				runEnds      int
				runEndErr    error
				parentRunID  = "unset"
			)
			dynamicCalls := 0
			agent := continueAgent(model, &dynamicCalls, WithHooks[string](Hook{
				OnRunStart: func(_ context.Context, rc *RunContext, prompt string) {
					starts = append(starts, prompt)
					parentRunID = rc.ParentRunID
				},
				OnTurnStart: func(_ context.Context, _ *RunContext, turn int) { turnStarts = append(turnStarts, turn) },
				OnModelRequest: func(_ context.Context, _ *RunContext, messages []ModelMessage) {
					if firstRequest == nil {
						firstRequest = append([]ModelMessage(nil), messages...)
					}
				},
				OnModelResponse: func(context.Context, *RunContext, *ModelResponse) { responses++ },
				OnToolStart: func(_ context.Context, _ *RunContext, id, _, _ string) {
					toolStarts = append(toolStarts, id)
				},
				OnToolEnd: func(_ context.Context, _ *RunContext, id, _, _ string, _ error) {
					toolEnds = append(toolEnds, id)
				},
				OnTurnEnd: func(_ context.Context, rc *RunContext, turn int, _ *ModelResponse) {
					turnEnds = append(turnEnds, turn)
					if turn == 1 {
						msgs := Snapshot(rc).Messages
						turnOneTail = msgs[len(msgs)-1]
					}
				},
				OnRunEnd: func(_ context.Context, _ *RunContext, _ []ModelMessage, err error) {
					runEnds++
					runEndErr = err
				},
			}))

			if _, err := entry.run(context.Background(), agent, "", WithMessages(history...), WithContinue()); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(starts, []string{""}) || parentRunID != "" {
				t.Fatalf("OnRunStart prompts = %q with parent %q, want one empty prompt and no parent", starts, parentRunID)
			}
			if !reflect.DeepEqual(turnStarts, []int{1, 2}) || !reflect.DeepEqual(turnEnds, []int{1, 2}) {
				t.Fatalf("turns started %v and ended %v, want [1 2] and [1 2]", turnStarts, turnEnds)
			}
			if !reflect.DeepEqual(firstRequest, history) {
				t.Fatalf("OnModelRequest first saw %#v, want the history unchanged", firstRequest)
			}
			if responses != 2 || !reflect.DeepEqual(toolStarts, []string{"call_2"}) || !reflect.DeepEqual(toolEnds, []string{"call_2"}) {
				t.Fatalf("responses %d, tool starts %v, tool ends %v; want 2, [call_2], [call_2]", responses, toolStarts, toolEnds)
			}
			req, ok := turnOneTail.(ModelRequest)
			if !ok || len(req.Parts) != 1 {
				t.Fatalf("Snapshot at the first OnTurnEnd ends with %#v, want the request of call_2's return", turnOneTail)
			}
			if tr, ok := req.Parts[0].(ToolReturnPart); !ok || tr.ToolCallID != "call_2" {
				t.Fatalf("Snapshot at the first OnTurnEnd ends with %#v, want the return of call_2", req.Parts[0])
			}
			if runEnds != 1 || runEndErr != nil {
				t.Fatalf("OnRunEnd fired %d times with %v, want once with nil", runEnds, runEndErr)
			}
		})
	}
}

func TestContinue_UsageAndLimitsCountFromThisRun(t *testing.T) {
	// The history's earlier response carries tokens. The run sends that
	// history unchanged, and counts only its own requests and tokens.
	history := historyEndingInToolReturns()
	earlier := history[1].(ModelResponse)
	earlier.Usage = Usage{InputTokens: 1000, OutputTokens: 1000}
	history[1] = earlier

	for _, entry := range continueEntries() {
		t.Run("usage/"+entry.name, func(t *testing.T) {
			model := NewTestModel(TextResponse("done"))
			dynamicCalls := 0
			agent := continueAgent(model, &dynamicCalls)
			result, err := entry.run(context.Background(), agent, "", WithMessages(history...), WithContinue())
			if err != nil {
				t.Fatal(err)
			}
			if calls := model.Calls(); len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, history) {
				t.Fatalf("model calls = %#v, want one call with the history unchanged", calls)
			}
			if result.Usage.Requests != 1 || result.Usage.InputTokens != 0 || result.Usage.OutputTokens != 0 {
				t.Fatalf("usage = %+v, want one request and none of the history's tokens", result.Usage)
			}
		})
		t.Run("request limit/"+entry.name, func(t *testing.T) {
			model := NewTestModel(ToolCallResponseWithID("lookup", `{"key":"k"}`, "call_2"), TextResponse("done"))
			dynamicCalls := 0
			agent := continueAgent(model, &dynamicCalls)
			_, err := entry.run(context.Background(), agent, "", WithMessages(history...), WithContinue(),
				WithRunUsageLimits(UsageLimits{RequestLimit: IntPtr(1)}))
			var limitErr *UsageLimitExceeded
			if !errors.As(err, &limitErr) {
				t.Fatalf("err = %v, want UsageLimitExceeded on the second request", err)
			}
			if calls := model.Calls(); len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, history) {
				t.Fatalf("model calls = %#v, want one call with the history unchanged", calls)
			}
		})
	}
}

func TestContinue_WithSnapshotContinuesTheRunState(t *testing.T) {
	snap := &RunSnapshot{
		Messages: historyEndingInToolReturns(),
		RunID:    "resumed-run",
		RunStep:  2,
		Usage:    RunUsage{Requests: 2, ToolCalls: 1},
	}
	model := NewTestModel(TextResponse("done"))
	dynamicCalls := 0
	var turns []int
	agent := continueAgent(model, &dynamicCalls, WithHooks[string](Hook{
		OnTurnStart: func(_ context.Context, _ *RunContext, turn int) { turns = append(turns, turn) },
	}))

	result, err := agent.Run(context.Background(), "", WithSnapshot(snap), WithContinue())
	if err != nil {
		t.Fatal(err)
	}
	calls := model.Calls()
	if len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, snap.Messages) {
		t.Fatalf("model calls = %#v, want one call with the snapshot's messages unchanged", calls)
	}
	if result.RunID != "resumed-run" || result.Usage.Requests != 3 || !reflect.DeepEqual(turns, []int{3}) {
		t.Fatalf("run %q, requests %d, turns %v; want resumed-run, 3, [3]", result.RunID, result.Usage.Requests, turns)
	}
}

func TestContinue_WithDeferredResultsMergesAsWithoutIt(t *testing.T) {
	history := []ModelMessage{continueSent(), continueResponse(continueCall("call_1"))}
	deferred := DeferredToolResult{ToolName: "lookup", ToolCallID: "call_1", Content: "approved"}

	sent := func(opts ...RunOption) []ModelMessage {
		t.Helper()
		model := NewTestModel(TextResponse("done"))
		dynamicCalls := 0
		agent := continueAgent(model, &dynamicCalls)
		if _, err := agent.Run(context.Background(), "", append([]RunOption{WithMessages(history...), WithDeferredResults(deferred)}, opts...)...); err != nil {
			t.Fatal(err)
		}
		msgs := model.Calls()[0].Messages
		// The merged request's timestamps are time.Now(); compare without them.
		last := msgs[len(msgs)-1].(ModelRequest)
		last.Timestamp = time.Time{}
		for i, p := range last.Parts {
			if tr, ok := p.(ToolReturnPart); ok {
				tr.Timestamp = time.Time{}
				last.Parts[i] = tr
			}
		}
		return append(append([]ModelMessage(nil), msgs[:len(msgs)-1]...), last)
	}

	without := sent()
	with := sent(WithContinue())
	if !reflect.DeepEqual(with, without) {
		t.Fatalf("with WithContinue the model received %#v, without %#v; want the same", with, without)
	}
}

func TestContinue_WithoutTheOptionTheInitialRequestIsStillAdded(t *testing.T) {
	history := historyEndingInToolReturns()
	model := NewTestModel(TextResponse("done"))
	dynamicCalls := 0
	agent := continueAgent(model, &dynamicCalls)

	if _, err := agent.Run(context.Background(), "next", WithMessages(history...)); err != nil {
		t.Fatal(err)
	}
	msgs := model.Calls()[0].Messages
	if len(msgs) != len(history)+1 || !reflect.DeepEqual(msgs[:len(history)], history) {
		t.Fatalf("model received %d messages, want the history and one new request", len(msgs))
	}
	added, ok := msgs[len(history)].(ModelRequest)
	if !ok || len(added.Parts) != 3 {
		t.Fatalf("added message = %#v, want a request of three parts", msgs[len(history)])
	}
	sys, ok1 := added.Parts[0].(SystemPromptPart)
	dyn, ok2 := added.Parts[1].(SystemPromptPart)
	user, ok3 := added.Parts[2].(UserPromptPart)
	if !ok1 || !ok2 || !ok3 || sys.Content != "SYS" || dyn.Content != "DYNAMIC" || user.Content != "next" {
		t.Fatalf("added request = %#v, want SYS, DYNAMIC and the prompt next", added.Parts)
	}
	if dynamicCalls != 1 {
		t.Fatalf("dynamic system prompt evaluated %d times, want 1", dynamicCalls)
	}
}

func TestContinue_InputGuardrailsDoNotRunOnAContinuedRun(t *testing.T) {
	// A continued run has no new input: its prompt passed the guardrails in
	// the run it continues.
	for _, entry := range continueEntries() {
		t.Run(entry.name, func(t *testing.T) {
			history := historyEndingInToolReturns()
			model := NewTestModel(TextResponse("done"))
			dynamicCalls := 0
			guardrailCalls := 0
			agent := continueAgent(model, &dynamicCalls,
				WithInputGuardrail[string]("nonempty", func(_ context.Context, prompt string) (string, error) {
					guardrailCalls++
					if prompt == "" {
						return prompt, errors.New("empty prompt")
					}
					return prompt, nil
				}))

			result, err := entry.run(context.Background(), agent, "", WithMessages(history...), WithContinue())
			if err != nil {
				t.Fatal(err)
			}
			if result.Output != "done" || guardrailCalls != 0 {
				t.Fatalf("output %q with the guardrail run %d times, want done and 0", result.Output, guardrailCalls)
			}
			if calls := model.Calls(); len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, history) {
				t.Fatalf("model calls = %#v, want one call with the history unchanged", calls)
			}
		})
	}
}

func TestContinue_ForcedToolChoiceIsResetOnceTheHistoryHasAToolCall(t *testing.T) {
	// With WithToolChoiceAutoReset, a run sends its forced choice until a
	// response calls a tool, and auto after. A continued run sends its first
	// request with the choice the run it continues would have sent.
	cases := []struct {
		name    string
		history []ModelMessage
		want    string
	}{
		{"only the user's request", []ModelMessage{continueSent()}, "required"},
		{"a response that called a tool", historyEndingInToolReturns(), "auto"},
		{"a response with no tool call", []ModelMessage{
			continueSent(),
			continueResponse(TextPart{Content: "not valid"}),
			continueRequest(RetryPromptPart{Content: "try again", Timestamp: continueTimestamp}),
		}, "required"},
	}
	for _, tc := range cases {
		for _, entry := range continueEntries() {
			t.Run(tc.name+"/"+entry.name, func(t *testing.T) {
				model := NewTestModel(TextResponse("done"))
				dynamicCalls := 0
				agent := continueAgent(model, &dynamicCalls,
					WithToolChoice[string](ToolChoiceRequired()), WithToolChoiceAutoReset[string]())

				if _, err := entry.run(context.Background(), agent, "", WithMessages(tc.history...), WithContinue()); err != nil {
					t.Fatal(err)
				}
				calls := model.Calls()
				if len(calls) != 1 || calls[0].Settings == nil || calls[0].Settings.ToolChoice == nil {
					t.Fatalf("model calls = %#v, want one call with a tool choice", calls)
				}
				if got := calls[0].Settings.ToolChoice.Mode; got != tc.want {
					t.Fatalf("first request's tool choice = %q, want %q", got, tc.want)
				}
				if !reflect.DeepEqual(calls[0].Messages, tc.history) {
					t.Fatalf("model received %#v, want the history unchanged", calls[0].Messages)
				}
			})
		}
	}
}

func TestContinue_FromASnapshotTheRunsPromptIsTheSnapshots(t *testing.T) {
	// The prompt is what hooks, tool-prepare functions and Snapshot see; it
	// is never sent again.
	for _, entry := range continueEntries() {
		t.Run(entry.name, func(t *testing.T) {
			snap := &RunSnapshot{Messages: historyEndingInToolReturns(), RunID: "resumed-run", RunStep: 1, Prompt: "what is k?"}
			model := NewTestModel(TextResponse("done"))
			dynamicCalls := 0
			var startPrompts, preparePrompts, snapshotPrompts []string
			agent := continueAgent(model, &dynamicCalls,
				WithToolsPrepare[string](func(_ context.Context, rc *RunContext, tools []ToolDefinition) []ToolDefinition {
					preparePrompts = append(preparePrompts, rc.Prompt)
					return tools
				}),
				WithHooks[string](Hook{
					OnRunStart: func(_ context.Context, _ *RunContext, prompt string) { startPrompts = append(startPrompts, prompt) },
					OnTurnEnd: func(_ context.Context, rc *RunContext, _ int, _ *ModelResponse) {
						snapshotPrompts = append(snapshotPrompts, Snapshot(rc).Prompt)
					},
				}))

			if _, err := entry.run(context.Background(), agent, "", WithSnapshot(snap), WithContinue()); err != nil {
				t.Fatal(err)
			}
			want := []string{"what is k?"}
			if !reflect.DeepEqual(startPrompts, want) || !reflect.DeepEqual(preparePrompts, want) || !reflect.DeepEqual(snapshotPrompts, want) {
				t.Fatalf("prompts at OnRunStart %q, tools prepare %q, Snapshot %q; want %q for each", startPrompts, preparePrompts, snapshotPrompts, want)
			}
			if calls := model.Calls(); len(calls) != 1 || !reflect.DeepEqual(calls[0].Messages, snap.Messages) {
				t.Fatalf("model calls = %#v, want one call with the snapshot's messages unchanged", calls)
			}
		})
	}
}
