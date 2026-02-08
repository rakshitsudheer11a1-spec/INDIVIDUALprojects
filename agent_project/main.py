from agents import planner, researcher, validator

task = "Explain how multi-agent AI systems improve task reliability"

print("🧠 Task:", task)

plan = planner(task)
print("\n📋 Planner Output:\n", plan)

research = researcher(plan)
print("\n🔍 Researcher Output:\n", research)

final_answer = validator(research)
print("\n✅ Validator Output (Final Answer):\n", final_answer)
