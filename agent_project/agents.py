from transformers import pipeline

# One lightweight local model for all agents
llm = pipeline(
    "text-generation",
    model="google/flan-t5-small"
)

def planner(task):
    prompt = f"""
    You are a planning agent.
    Break the following task into clear steps.

    Task: {task}
    """
    return llm(prompt, max_length=150, do_sample=False)[0]["generated_text"]

def researcher(plan):
    prompt = f"""
    You are a research agent.
    Use the plan below and generate useful information.

    Plan:
    {plan}
    """
    return llm(prompt, max_length=200, do_sample=False)[0]["generated_text"]

def validator(output):
    prompt = f"""
    You are a validation agent.
    Review the output below and improve clarity and correctness.

    Output:
    {output}
    """
    return llm(prompt, max_length=200, do_sample=False)[0]["generated_text"]
