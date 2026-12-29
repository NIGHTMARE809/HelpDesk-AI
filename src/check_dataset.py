
import os

DATASET_PATH = r"C:\Users\Admin\Chatbot\cornell_movie_dialogs_corpus\cornell movie-dialogs corpus"

file_path = os.path.join(DATASET_PATH, "movie_lines.txt")

print("File exists:", os.path.exists(file_path))
print("\nReading first 5 lines:\n")

with open(file_path, "r", encoding="iso-8859-1") as file:
    for i in range(5):
        line = file.readline()
        print(repr(line))
