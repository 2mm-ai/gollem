package core

import (
	"context"
	"errors"
	"fmt"
)

// ErrCannotContinue is returned by Run, RunStream and Iter when WithContinue
// is given and the run cannot go on from its history as it is: the history is
// empty or does not end with a ModelRequest that has parts, or a prompt or
// initial request parts were given. It is not returned when deferred results
// take precedence (see WithContinue).
var ErrCannotContinue = errors.New("core: cannot continue the run")

// WithContinue makes the run go on from the history given with WithMessages
// or WithSnapshot exactly as it is. A continued run has no new input: no
// request is added (no system prompt, no dynamic system prompt, no
// knowledge-base context and no user prompt) and the input guardrails do not
// run. The first model request sends that history through what every request
// goes through: history processors, auto-context, message interceptors and
// middleware.
//
// Use it to resume a run whose last recorded message is a request, for
// example the tool results of a turn whose next model call was cut off. The
// history must end with a ModelRequest that has parts, and the prompt must be
// empty with no WithInitialRequestParts; otherwise the run returns
// ErrCannotContinue before any hook fires and before any model request. The
// caller must make sure every tool call in the history has its result; that
// is not checked. Tool state given with WithToolState or WithSnapshot is
// restored into the agent before the history is checked, as for any run.
//
// The model, tools, hooks and system prompts come from the agent as for any
// run, and deps, settings and limits from the run options. Usage, limits and
// turn numbers count from zero unless WithSnapshot restores them. The run's
// prompt, as hooks, tool-prepare functions and Snapshot see it, is the
// snapshot's prompt with WithSnapshot and empty with WithMessages alone; it
// is never sent again. With WithToolChoiceAutoReset, the first request's tool
// choice is already reset if the history holds a response that called a
// tool, as the run it continues would have sent it.
//
// WithDeferredResults with a non-empty history takes precedence, as it does
// without this option: the deferred results are merged, the input guardrails
// run, and a prompt or initial request parts are dropped rather than refused.
// WithContinue then changes nothing.
func WithContinue() RunOption {
	return func(c *runConfig) {
		c.continueRun = true
	}
}

// continues reports whether a run with this config and history continues:
// deferred results with a non-empty history take precedence.
func (c *runConfig) continues(messages []ModelMessage) bool {
	return c.continueRun && (len(c.deferredResults) == 0 || len(messages) == 0)
}

// applyRunInput applies the input guardrails to the prompt of a run that does
// not continue. A run that continues has no new input: it is refused if it
// cannot continue, and its prompt is the snapshot's, never sent again.
func (a *Agent[T]) applyRunInput(ctx context.Context, cfg *runConfig, state *RunState, deps any, prompt string, emitHooks bool) (string, error) {
	if !cfg.continues(state.messages) {
		return a.applyInputGuardrails(ctx, state, deps, prompt, emitHooks)
	}
	if err := checkContinue(state.messages, prompt, cfg.initialRequestParts); err != nil {
		return prompt, err
	}
	if cfg.snapshot != nil {
		return cfg.snapshot.Prompt, nil
	}
	return "", nil
}

// continueSettings returns the settings a continued run starts with. With
// WithToolChoiceAutoReset, a run resets its tool choice to auto after a
// response that called a tool; a continued run whose history holds one
// starts with the choice reset.
func (a *Agent[T]) continueSettings(cfg *runConfig, messages []ModelMessage, settings *ModelSettings) *ModelSettings {
	if !cfg.continues(messages) || !a.toolChoiceAutoReset {
		return settings
	}
	if a.toolChoice == nil && (settings == nil || settings.ToolChoice == nil) {
		return settings
	}
	for _, msg := range messages {
		if resp, ok := msg.(ModelResponse); ok && len(resp.ToolCalls()) > 0 {
			s := ModelSettings{}
			if settings != nil {
				s = *settings
			}
			s.ToolChoice = ToolChoiceAuto()
			return &s
		}
	}
	return settings
}

// checkContinue reports whether a run can go on from messages as they are.
func checkContinue(messages []ModelMessage, prompt string, initialRequestParts []ModelRequestPart) error {
	if prompt != "" || len(initialRequestParts) > 0 {
		return fmt.Errorf("%w: a continued run takes no prompt and no initial request parts", ErrCannotContinue)
	}
	if len(messages) == 0 {
		return fmt.Errorf("%w: the history is empty", ErrCannotContinue)
	}
	if last, ok := messages[len(messages)-1].(ModelRequest); !ok || len(last.Parts) == 0 {
		return fmt.Errorf("%w: the history does not end with a model request that has parts", ErrCannotContinue)
	}
	return nil
}
