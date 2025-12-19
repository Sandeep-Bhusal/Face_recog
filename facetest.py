from deepface import DeepFace

# result = DeepFace.verify(img1_path = "profile.jpg", img2_path = "IMG-20240914-WA0009.jpg", model_name='ArcFace')

# print(result)

# objs = DeepFace.analyze(
#   img_path = "profile.jpg", actions = ['age', 'gender', 'race', 'emotion']
# )
# print(objs)



result1 = DeepFace.verify(
    img1_path="Gemini_Generated_Image_jolu68jolu68jolu.png",
    img2_path="profile.jpg",
    model_name="ArcFace",
    detector_backend="retinaface",   # much better than opencv
    distance_metric="cosine",
    enforce_detection=True
)
print(result1)
print("Verified:", result1["verified"])
print("Distance:", result1["distance"])
