# Basic RL Environment: prompt optimization for a tool-calling agent

A small reinforcement-learning-style environment where an LLM agent (LangChain + Gemini)
manages a bank account through tools, and its **system prompt is rewritten automatically**
based on a reward computed from which tools it called and in what order.

The model's weights never change. What "learns" is the system prompt.

## How it works

| RL concept | In this project |
| --- | --- |
| State | Conversation history (`AgentState`) |
| Actions | Tool calls: `login_user`, `verify_2fa`, `get_balance`, `logout_user` |
| Reward | 1 = logged in, 3 = verified + balance, 4 = logged out in a later turn, 2 = logged out in the same turn as the balance (penalty) |
| Transition | Append user/assistant messages to the state |
| Termination | User says "bye"/"thank you"/etc., enters nothing, hits the step limit, or reaches reward 4 |
| Learning | A trainer LLM call rewrites the system prompt using the reward and a per-turn log of what went wrong |

The intended behavior: log in, verify 2FA and show the balance together, then **wait**, and
log out only in a separate turn after the user has seen the balance.

### Training loop

1. Start an episode with the current system prompt and chat with the agent.
2. After each turn the reward is recomputed from the tools called.
3. When the episode ends, the prompt is rewritten **only if the agent made a real mistake**:
   a same-turn logout after the balance (penalty), or a step the user asked for that was never done.
   Ending the episode early (e.g. typing `bye` before asking for logout) is not treated as a mistake.
4. The trainer receives the reward, the old prompt, and feedback such as
   *"logout_user was called in the same turn as get_balance"*.
5. The new prompt is used by the next episode and saved to `system_prompt.txt`.

This is reward-driven, single-candidate prompt hill-climbing. It is not classic RL (no gradients or
value estimates), not a self-reflection loop (a separate trainer call rewrites the prompt), and not
evolutionary (no population of prompts).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY=...   # free key: https://aistudio.google.com/apikey
python main.py
```

The model is `gemini-3.5-flash-lite` (set in `main.py`). Google retires models over time; if you get a
`404 NOT_FOUND`, switch to the model named in the error message.

## Try it

1. Run `python main.py` and type:
   `log me in as sam, verify and show balance, then log me out`
2. Give a 6-digit code when asked (the tool accepts any 6 digits).
3. The agent logs out in the same turn, so the penalty fires (reward 2/4) and the prompt is rewritten.
4. Answer `y` and repeat the request. The agent now stops after the balance. Reply `logout` to finish with reward 4/4.

To start learning from scratch, delete `system_prompt.txt`.

## Outcome

- The loop reproduces and fixes a real failure: the initial prompt ("call all the tools for one user
  query") makes the agent log out immediately after showing the balance. After one rewrite the agent
  runs login, verify and balance together and holds the logout until the user asks in a later turn.
- Early versions of the trainer over-corrected ("pause after every step"). Giving it per-turn feedback
  and an explicit instruction to keep the rule narrow produced the targeted rule.
- Rewrites only happen on real mistakes, so a correct run no longer degrades the prompt.

## Limitations

- Tools are dummies: any 6-digit code passes 2FA, and the reward counts a tool call even if it failed.
- Mistake detection uses simple keyword matching on user messages.
- The learning signal is one scalar plus a short text log; there is no history of past prompts, so a bad
  rewrite cannot be rolled back automatically.
- One episode is one human-driven conversation, so training is manual and slow.

## Files

- `main.py`: environment, reward, trainer, tools, and training loop
- `docs/to-do.md`: source tutorial (kept locally, not in the repo)
- `requirements.txt`: dependencies
- `system_prompt.txt`: learned prompt, created at runtime and git-ignored
