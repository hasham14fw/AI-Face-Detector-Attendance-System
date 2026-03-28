import pickle
import os
import numpy as np

# This is where we keep all the student metadata and images
DB_FILE = "students_db.pkl"
IMAGES_DIR = "images"

class StudentDB:
    """
    Manages the persistent list of registered students, including their unique face embeddings
    and stored photos for recognition.
    """
    def __init__(self, db_file=DB_FILE):
        self.db_file = db_file
        self.students = {} # Maps student names to their data dict {embedding, image_path}
        self.load()

    def load(self):
        """Loads the existing student database from a pickle file. Handles upgrading older versions if found."""
        if os.path.exists(self.db_file):
            try:
                with open(self.db_file, 'rb') as f:
                    data = pickle.load(f)
                
                # If we're coming from a very old version of the app, migrate the format
                if isinstance(data, dict) and len(data) > 0:
                    first_val = list(data.values())[0]
                    if not isinstance(first_val, dict):
                        print("Upgrading legacy database format...")
                        self.students = {name: {'embedding': emb, 'image_path': None} for name, emb in data.items()}
                    else:
                        self.students = data
                else:
                    self.students = data
                print(f"I found {len(self.students)} students in the database.")
            except Exception as e:
                print(f"Hm, I had trouble loading the database: {e}")
                self.students = {}
        else:
            self.students = {}
            print("No database found, so I started a fresh one.")

    def save(self):
        """Persists the current student list to disk."""
        try:
            with open(self.db_file, 'wb') as f:
                pickle.dump(self.students, f)
            print("Successfully saved the database.")
        except Exception as e:
            print(f"Wait, I couldn't save the database: {e}")

    def add_student(self, name, embedding, image_path=None):
        """Registers a new student or updates an existing one with their face data."""
        if name in self.students:
            print(f"Looks like {name} is already here. Updating their data...")
        else:
            print(f"Adding {name} to our records...")
        
        self.students[name] = {
            'embedding': embedding,
            'image_path': image_path
        }
        self.save()

    def get_student_names(self):
        """Returns a simple list of all registered names."""
        return list(self.students.keys())
    
    def match_face(self, current_embedding, recognizer, threshold=0.363):
        """
        Compares a detected face embedding against everyone in our database.
        Returns the name of the best match if it passes our similarity threshold.
        """
        max_score = 0.0
        best_match = None

        for name, data in self.students.items():
            db_embedding = data['embedding']
            score = recognizer.match(current_embedding, db_embedding)
            
            # We want to track the highest similarity score we've found so far
            if score > max_score:
                max_score = score
                best_match = name
        
        # If the highest score is above our threshold, we're confident it's a match
        if max_score >= threshold:
            return best_match, max_score
        else:
            return None, max_score
