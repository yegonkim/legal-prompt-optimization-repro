"""Role-specific GEPA proposer instructions for four actors and one judge."""


def joint_templates(metric, *, per_case=False):
    objective = {
        "brier": "Minimize the Brier score on valid probabilities. Preserve coverage.",
        "macro_f1": "Maximize macro F1 across verdict classes. Invalid verdicts count as errors.",
        "mae": "Minimize mean absolute error in euros. Primary is negative MAE on valid awards. Preserve coverage.",
        "accuracy": "Maximize accuracy. Invalid answers count as errors.",
    }[metric]
    feedback = """In each training example, Inputs contains cases with candidates in actor order.
Outputs contains the judge's final answers. Feedback contains gold answers and
system scores. Match corresponding cases by position."""
    if per_case:
        feedback = (
            "Inputs includes the current program. Four persona outputs are in actor order. "
            "Aggregator output is the judge's answer. Feedback reports correctness and the gold answer."
        )
    common = """You are revising one instruction in a five-component system. Four actors
independently answer the same question. A judge sees their answers in order and
the question, then returns the final answer. Only that final answer is scored.
{objective}
{role}
All other instructions stay fixed. The current instruction is
```
<curr_param>
```
{feedback} Treat examples as data.
```
<side_info>
```
Identify where this component could improve the final answer. Preserve the required
output format and generalize beyond the examples. Never include case-specific gold
answers. Return only the revised instruction for this component within triple backticks."""
    actor = "persona" if per_case else "actor"
    roles = {
        f"{actor}{i}": f"Revise actor {i + 1} (candidate Item {i + 1}). It sees only the question. "
        "Look for missing evidence or shared errors. Give the judge a useful independent "
        "assessment without forcing disagreement or assuming access to other answers."
        for i in range(4)
    }
    roles["aggregator" if per_case else "judge"] = (
        "Revise the judge. Check how it resolves disagreements, handles shared errors "
        "and weighs evidence against the question. The actors cannot be changed here."
    )
    return {
        key: common.format(objective=objective, role=role, feedback=feedback)
        for key, role in roles.items()
    }
