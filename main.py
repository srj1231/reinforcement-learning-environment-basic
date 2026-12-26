"""Basic RL environment: trains a LangGraph agent by rewriting its system prompt
based on a reward computed from the sequence of tool calls.

Setup:
    pip install -r requirements.txt
    export GOOGLE_API_KEY=...   # free key: https://aistudio.google.com/apikey
"""
import os
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import add_messages
from langchain.agents import create_agent

GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=GOOGLE_API_KEY)


# ---------- State ----------
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    remaining_steps: int  # used by LangGraph's tool-calling retry limit


# ---------- Actions ----------
expected_actions = ["login_user", "verify_2fa", "get_balance", "logout_user"]


# ---------- Reward ----------
def compute_reward(called_tools, premature_logout=False):
    """
    1 -> login_user
    3 -> verify_2fa and get_balance (after login)
    4 -> logout_user in a later turn than get_balance
    -1 -> premature_logout: logout_user was called in the same turn as get_balance
    """
    called = [t.lower() for t in called_tools]
    reward = 0

    if any("login" in t for t in called):
        reward = 1
        if any("verify" in t for t in called) and any("balance" in t for t in called):
            reward = 3
            if any("logout" in t for t in called):
                reward = -1 if premature_logout else 4
    return reward


# ---------- Helpers ----------
def message_text(message) -> str:
    """Return plain text from a message (Gemini returns a list of content blocks)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


# ---------- Transition ----------
def transition(state, message: AnyMessage):
    state["messages"].append(message)
    return state


# ---------- Termination ----------
def check_episode_termination(messages):
    text = message_text(messages[-1]).lower()
    end_signals = ["thank you", "bye", "goodbye", "logged out", "session ended"]
    return any(signal in text for signal in end_signals)


# ---------- Learning mechanism ----------
REQUEST_KEYWORDS = {
    "login_user": ["log me in", "log in", "login"],
    "verify_2fa": ["verify", "2fa"],
    "get_balance": ["balance"],
    "logout_user": ["log me out", "log out", "logout"],
}


def missing_steps(turn_log):
    """Tools the user asked for in a turn the agent handled but that were never called."""
    called = {t for _, tools in turn_log for t in tools}
    requested = set()
    balance_seen = False  # logout is only owed once the balance was shown in an earlier turn
    for user, tools in turn_log:
        for tool, words in REQUEST_KEYWORDS.items():
            if any(w in user.lower() for w in words):
                if tool == "logout_user" and not balance_seen:
                    continue  # asked up front: the agent is right to defer it
                requested.add(tool)
        balance_seen = balance_seen or "get_balance" in tools
    return [t for t in expected_actions if t in requested and t not in called]


def build_feedback(turn_log, premature_logout, missing=()):
    """Describe what happened per turn, plus the specific failure, for the trainer."""
    lines = [
        f"Turn {i}: user said {user!r}; tools called: {', '.join(tools) or 'none'}"
        for i, (user, tools) in enumerate(turn_log, 1)
    ]
    if premature_logout:
        lines.append(
            "FAILURE: logout_user was called in the same turn as get_balance. The agent must "
            "stop and reply after get_balance, and call logout_user only in a LATER turn, "
            "after the user has seen the balance -- even if the user requested the logout "
            "in the same message."
        )
    if missing:
        lines.append(
            f"FAILURE: the user asked for these actions but the agent never called them: "
            f"{', '.join(missing)}."
        )
    return "\n".join(lines)


def update_prompt(reward_score, existing_prompt, actions_list, feedback=""):
    learning_prompt = f"""
    You are a reinforcement learning (RL) trainer helping another AI agent improve its system prompt.

    The agent performs specific actions during an episode and receives a reward score out of 4.
    Your task is to update the system prompt so that the agent performs better (achieves the maximum reward of 4/4).

    Follow these steps carefully:

    1. Understand the context
      - Read the existing system prompt.
      - Read the actions the agent can perform.
      - Read the reward score (lower = needs significant improvement, higher = minor refinement).

    2. Analyze weaknesses
      - Identify what might be missing, ambiguous, or poorly phrased in the existing prompt that could lead to suboptimal tool usage or wrong sequencing.
      - Consider how to make the prompt clearer about the logical order of actions.

    3. Plan improvements
      - If the reward score is low (0-1): make strong structural and behavioral changes.
      - If the reward score is moderate (2-3): refine existing instructions, clarify the step order, or add missing constraints.
      - If the reward score is high (4): make minimal or no changes; only polish the wording if needed.

    4. Rewrite the prompt
      - Write a clear, professional, and concise updated system prompt.
      - Keep the rule NARROW. Only the logout must wait for its own turn (after the balance
        has been shown). Login, 2FA verification and the balance check should still be done
        together in one turn without asking the user for permission; ask only for missing
        inputs such as the username or the 6-digit 2FA code.
      - Never log the user out unless they explicitly ask, and never in the same turn as the balance.

    5. Output format
      - Return **only** the updated system prompt text -- do not include explanations or analysis.

    ---

    **Inputs:**
    - Reward Score: {reward_score}
    - Existing Prompt:
    {existing_prompt}

    - Actions List:
    {actions_list}

    - Episode feedback (what the agent did, turn by turn, and what went wrong):
    {feedback}

    Use the feedback to target the exact mistake. An agent that finishes a tool loop inside
    one turn is NOT waiting; it must end its turn and reply to the user before the logout.
    Do not make the agent hesitant about the other steps.

    Now, produce the improved system prompt following the above reasoning steps.
    """
    return message_text(llm.invoke(learning_prompt)).strip()


# ---------- Tools ----------
def login_user(username: str) -> str:
    """Log the user into their account."""
    return f"{username} successfully logged in."


def verify_2fa(code: str) -> str:
    """Verify the user's identity with the 6-digit 2FA code they provide. Never guess a code."""
    if code.strip().isdigit() and len(code.strip()) == 6:
        return "2FA verification passed."
    return "2FA verification failed: a 6-digit code is required."

def get_balance() -> str:
    """Retrieve the user's current account balance."""
    return "Your account balance is $10,000."


def logout_user() -> str:
    """Safely log the user out of the system when the user asks to log him out."""
    return "Logged out successfully."


system_prompt = """
You are an account management assistant.

The user may need to:
1. log in,
2. verify 2FA,
3. check their account balance, and
4. log out.

Call all the tools for one user query to get responses.
"""

# The learned prompt is saved here so training resumes across runs.
# Delete this file to start again from the original prompt above.
PROMPT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.txt")


def load_prompt():
    global system_prompt
    if os.path.exists(PROMPT_FILE):
        with open(PROMPT_FILE, encoding="utf-8") as f:
            saved = f.read().strip()
        if saved:
            system_prompt = saved
            print(f"Loaded learned prompt from {PROMPT_FILE}")


def save_prompt():
    with open(PROMPT_FILE, "w", encoding="utf-8") as f:
        f.write(system_prompt)


def get_agent(prompt):
    return create_agent(
        model=llm,
        tools=[login_user, verify_2fa, get_balance, logout_user],
        system_prompt=prompt,
        state_schema=AgentState,
    )


# ---------- Training loop ----------
def run_training():
    global system_prompt
    load_prompt()

    while True:
        agent = get_agent(system_prompt)
        agent_state = {"messages": [], "remaining_steps": 10}
        called_tools = []
        premature_logout = False
        turn_log = []  # (user message, tools called that turn)
        total_reward = 0
        step = 0

        user_input = input("User: ")
        agent_state = transition(agent_state, HumanMessage(content=user_input))

        while True:
            print(f"\n--- Step {step + 1} ---")

            result = agent.invoke(agent_state)
            print(f"Assistant: {message_text(result['messages'][-1])}")

            tool_names = [
                call["name"]
                for msg in result["messages"]
                if getattr(msg, "tool_calls", None)
                for call in msg.tool_calls
            ]

            turn_log.append((user_input, tool_names))

            if tool_names:
                called_tools.extend(tool_names)
                called_tools = list(dict.fromkeys(called_tools))  # dedupe, keep order

                # Penalty is judged per turn: balance and logout in the same turn.
                if "get_balance" in tool_names and "logout_user" in tool_names:
                    premature_logout = True

                reward_with_all = compute_reward(called_tools, premature_logout)
                if reward_with_all == -1:
                    baseline = compute_reward(
                        [t for t in called_tools if "logout" not in t.lower()]
                    )
                    total_reward = max(baseline - 1, 0)
                    print("Penalty applied: logged out immediately after showing balance.")
                else:
                    total_reward = reward_with_all

                print(f"Tools called: {', '.join(tool_names)}")
                print(f"Reward progress: {total_reward} / 4")
            else:
                print("No tool call detected this turn.")

            agent_state = transition(agent_state, result["messages"][-1])

            # Reward 4 means the whole task is done; stop so rewards don't carry over.
            if total_reward == 4:
                print("\nTask complete. Ending episode.")
                break

            agent_state["remaining_steps"] -= 1
            if agent_state["remaining_steps"] <= 0:
                print("\nStep limit reached. Ending episode.")
                break

            user_input = input("\nUser: ")
            if not user_input.strip():
                print("No user input. Ending episode.")
                break

            agent_state = transition(agent_state, HumanMessage(content=user_input))

            if check_episode_termination(agent_state["messages"]):
                print("\nEpisode terminated by user.")
                break

            step += 1

        print(f"\nEpisode finished with total reward: {total_reward}")

        # Only learn from real mistakes. A reward below 4 alone isn't one: the user
        # may simply have ended the episode before asking for the last step.
        missing = missing_steps(turn_log)
        if premature_logout or missing:
            print("\nUpdating system prompt based on reward...")
            feedback = build_feedback(turn_log, premature_logout, missing)
            system_prompt = update_prompt(
                total_reward, system_prompt, expected_actions, feedback
            )
            save_prompt()
            print("\nUpdated System Prompt:\n", system_prompt)
        else:
            print("\nNo agent mistake detected. No prompt update needed.")

        if input("\nStart another episode? (y/n): ").lower().strip() != "y":
            print("Ending training session.")
            break


if __name__ == "__main__":
    run_training()
