import json

import pytest

from sidepulse import herdr
from sidepulse.program_adapter import hook_report
from sidepulse.program_status import ProgramState


@pytest.mark.parametrize('marker', ['prompt', 'transcript'])
@pytest.mark.parametrize('occupant', ['worker', 'ordinary'])
def test_suppression_clears_only_the_workers_pane(monkeypatch, tmp_path, marker, occupant):
    pane = herdr.terminal_scope(herdr.server_prefix(str(tmp_path)), 'terminal-1')
    monkeypatch.setattr(herdr, 'current_pane_scope', lambda: pane)
    monkeypatch.setenv('CODEX_HOME', str(tmp_path))

    def hook(session, event, **fields):
        return hook_report('codex', {'session_id': session, 'hook_event_name': event, **fields})

    state = ProgramState()
    try:
        state.submit(hook('worker', 'SessionStart'))
        if occupant == 'ordinary':
            state.submit(hook('ordinary', 'UserPromptSubmit', prompt='Run the tests'))
        assert [row.session_id for row in state.statuses()] == [occupant]

        if marker == 'prompt':
            identifying = hook('worker', 'UserPromptSubmit', cwd=str(tmp_path / 'memories_v2'),
                               prompt='Consolidate the supplied rollout summaries into `memory_summary.md`',
                               transcript_path=None)
        else:
            path = tmp_path / 'rollout.jsonl'
            path.write_text(json.dumps({'type': 'session_meta', 'payload': {
                'id': 'worker', 'source': {'internal': 'memory_consolidation'},
            }}) + '\n')
            identifying = hook('worker', 'PreToolUse', tool_name='exec_command', transcript_path=str(path))
        state.submit(identifying)
        state.submit(hook('worker', 'PostToolUse', tool_name='exec_command'))
        state.submit(herdr._agent_report(pane, {'agent': 'codex', 'agent_status': 'working',
                                                'agent_session': {'kind': 'id', 'value': 'worker'}}))
        expected = [] if occupant == 'worker' else ['ordinary']
        assert [row.session_id for row in state.statuses(include_closed=True)] == expected
        pane_events = [event for _, event in state.pending_events('observer') if event['scope'] == pane]
        assert [event['status']['state'] for event in pane_events] == ['clear' if occupant == 'worker' else 'working']
    finally:
        state.close()
