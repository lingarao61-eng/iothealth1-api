import pickle

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

print("Label classes:", le.classes_)
