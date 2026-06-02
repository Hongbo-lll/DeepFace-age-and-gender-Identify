from deepface import DeepFace

result = DeepFace.analyze(
    img_path="/Users/crystal/Desktop/Chaobaxiaolongge.jpeg",
    actions=["age"],
    enforce_detection=False
)

print(result)
print("预测年龄:", result["age"])