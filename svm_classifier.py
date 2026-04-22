import numpy as np
from sklearn import svm
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os
import re

class ArabicLawClassifier:
    """SVM classifier trained on YOUR 15 laws for document filtering."""
    
    def __init__(self):
        self.svm = svm.SVC(kernel='linear')
        self.vectorizer = TfidfVectorizer(max_features=500)
        self.law_categories = {}  # law_id -> category
        self.category_to_laws = {}  # category -> [law_ids]
        
    def train_from_law_files(self):
        """
        Train SVM using the 15 law text files in data/ folder.
        Each law file is a training example.
        """
        print("Training SVM with law files...")
        
        texts = []
        categories = []
        
        # Map your law filenames to IDs
        law_files = [
            ('law1', 'law4 - قانون الاجراءات الجزائية.txt'),
            ('law2', 'law2-  قانون الأسرة.txt'),
            ('law3', 'law3-  قانون المدني.txt'),
            ('law4', 'law4 - قانون الاجراءات الجزائية.txt'),
            ('law5', 'law5-  قانون العمال.txt'),
            ('law6', 'law6-القانون الإداري.txt'),
            ('law7', 'law6-القانون الإداري.txt'),
            ('law8', 'law8-قانون العقار.txt'),
            ('law9', 'law9-قانون المحروقات والطاقة.txt'),
            ('law10', 'law10-قانون_الإجراءات_المدنية_والإدارية.txt'),
            ('law11', 'law11- القانون التجـاري.txt'),
            ('law12', 'law12- قانون الاستثمار.txt'),
            ('law13', 'law13- قانون الجمارك.txt'),
            ('law14', 'law14- قانون الصفقات العمومية.txt'),
            ('law15', 'law15- قانون الضرائب.txt')
        ]
        
        for law_id, filename in law_files:
            filepath = os.path.join('data', filename)
            
            if os.path.exists(filepath):
                # Read Arabic text
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                # Extract category from filename
                category = self._extract_category_from_filename(filename)
                
                # Store mapping
                self.law_categories[law_id] = category
                if category not in self.category_to_laws:
                    self.category_to_laws[category] = []
                self.category_to_laws[category].append(law_id)
                
                # Add to training data
                texts.append(text[:2000])  # Use first 2000 chars
                categories.append(category)
                print(f"  ✓ Added {law_id}: {filename} -> {category}")
            else:
                print(f"  ✗ File not found: {filepath}")
        
        if not texts:
            print("No law files found to train SVM!")
            return self
        
        # Train SVM
        X = self.vectorizer.fit_transform(texts)
        self.svm.fit(X, categories)
        
        print(f"SVM trained with {len(texts)} laws, {len(set(categories))} categories")
        return self
    
    def _extract_category_from_filename(self, filename):
        """Extract category from Arabic filename."""
        if 'الأسرة' in filename:
            return 'أحوال شخصية'
        elif 'المدني' in filename:
            return 'قانون مدني'
        elif 'الجزائية' in filename:
            return 'قانون جزائي'
        elif 'العمومية' in filename:
            return 'صفقات عمومية'
        elif 'العمال' in filename:
            return 'قانون عمل'
        elif 'البيئة' in filename:
            return 'قانون بيئة'
        elif 'المقارنة' in filename:
            return 'قانون مقارن'
        elif 'المحروقات' in filename or 'الطاقة' in filename:
            return 'محروقات وطاقة'
        elif 'الجمرات' in filename:
            return 'قانون جمركي'
        elif 'الضرائب' in filename:
            return 'قانون ضريبي'
        elif 'الاستثمار' in filename:
            return 'قانون استثمار'
        elif 'البحري' in filename:
            return 'قانون بحري'
        elif 'الإداري' in filename:
            return 'قانون إداري'
        elif 'المقويات' in filename:
            return 'صحة وأدوية'
        elif 'الإجراءات المدنية' in filename:
            return 'إجراءات مدنية'
        else:
            return 'عام'
    
    def predict_category(self, query):
        """Predict which category a query belongs to."""
        query_vec = self.vectorizer.transform([query])
        try:
            category = self.svm.predict(query_vec)[0]
            return category
        except:
            return 'عام'
    
    def get_relevant_law_ids(self, query):
        """Get ONLY laws from the predicted category."""
        category = self.predict_category(query)
        relevant_ids = self.category_to_laws.get(category, [])
        
        print(f"SVM Filter: Query '{query}' → Category: {category} → Laws: {relevant_ids}")
        return relevant_ids
    
    def save_model(self, path='svm_model.pkl'):
        """Save trained model."""
        with open(path, 'wb') as f:
            pickle.dump({
                'svm': self.svm,
                'vectorizer': self.vectorizer,
                'law_categories': self.law_categories,
                'category_to_laws': self.category_to_laws
            }, f)
        print(f"Model saved to {path}")
    
    def load_model(self, path='svm_model.pkl'):
        """Load trained model."""
        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.svm = data['svm']
                self.vectorizer = data['vectorizer']
                self.law_categories = data['law_categories']
                self.category_to_laws = data['category_to_laws']
            print(f"Model loaded from {path}")
        else:
            print(f"Model file {path} not found")
        return self