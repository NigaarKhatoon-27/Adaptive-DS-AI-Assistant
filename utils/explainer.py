def generate_explanation(task_type, best_model, score, level):

    if level == "Beginner":
        return (
            f"The AI detected a {task_type} problem. "
            f"{best_model} performed best with score {score}."
        )

    return (
        f"The system identified this as a {task_type} task. "
        f"{best_model} achieved the highest performance score of {score} "
        f"based on evaluation metrics and dataset characteristics."
    )