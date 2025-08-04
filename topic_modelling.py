import json
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

class BengaliLDATopicModeling:
    def __init__(self, df, text_column='transcript'):
        """
        Initialize the LDA topic modeling class
        
        Parameters:
        df (pandas.DataFrame): DataFrame containing the transcripts
        text_column (str): Name of the column containing transcripts
        """
        self.df = df.copy()
        self.text_column = text_column
        self.processed_texts = None
        self.vectorizer = None
        self.lda_model = None
        self.feature_matrix = None
        
    def preprocess_bengali_text(self, text):
        """
        Preprocess Bengali text for LDA modeling
        
        Parameters:
        text (str): Raw Bengali text
        
        Returns:
        str: Preprocessed text
        """
        if pd.isna(text):
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove English characters and numbers
        text = re.sub(r'[a-zA-Z0-9]', ' ', text)
        
        # Remove punctuation and special characters, keep Bengali characters
        text = re.sub(r'[^\u0980-\u09FF\s]', ' ', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def create_bengali_stopwords(self):
        """
        Create a list of common Bengali stopwords
        
        Returns:
        list: List of Bengali stopwords
        """
        # bengali_stopwords = [
        #     'আমি', 'তুমি', 'সে', 'আমরা', 'তোমরা', 'তারা', 'আমার', 'তোমার', 'তার',
        #     'আমাদের', 'তোমাদের', 'তাদের', 'এই', 'সেই', 'ওই', 'যে', 'যা', 'কি', 'কী',
        #     'কেন', 'কিভাবে', 'কোথায়', 'কখন', 'কে', 'কাকে', 'কার', 'কাদের', 'হয়', 'হবে',
        #     'হয়েছে', 'হয়েছিল', 'হচ্ছে', 'করে', 'করেছে', 'করব', 'করবে', 'করেছিল',
        #     'বলে', 'বলেছে', 'বলব', 'বলবে', 'আছে', 'আছিল', 'ছিল', 'থাকে', 'থাকবে',
        #     'দেয়', 'দিয়ে', 'নেয়', 'নিয়ে', 'পারে', 'পারি', 'পারো', 'পারেন', 'জানি',
        #     'জানো', 'জানেন', 'জানে', 'দেখি', 'দেখো', 'দেখেন', 'দেখে', 'যায়', 'যাবে',
        #     'যাচ্ছে', 'আসে', 'আসবে', 'আসছে', 'গেছে', 'গেল', 'এবং', 'বা', 'কিন্তু',
        #     'তবে', 'যদি', 'তাহলে', 'অথবা', 'না', 'নি', 'নেই', 'হাঁ', 'অ', 'উ',
        #     'ও', 'এ', 'ই', 'অনেক', 'একটা', 'একটি', 'কয়েক', 'সব', 'সকল'
        # ]
        bengali_stopwords = json.load(open("stopwords-bn.json", "r"))
        return bengali_stopwords
    
    def preprocess_data(self):
        """
        Preprocess all texts in the dataframe
        """
        print("Preprocessing Bengali texts...")
        self.processed_texts = self.df[self.text_column].apply(self.preprocess_bengali_text)
        
        # Remove empty texts
        mask = self.processed_texts.str.len() > 0
        self.processed_texts = self.processed_texts[mask]
        self.df = self.df[mask].reset_index(drop=True)
        
        print(f"Preprocessed {len(self.processed_texts)} documents")
        return self.processed_texts
    
    def create_feature_matrix(self, max_features=1000, min_df=2, max_df=0.95):
        """
        Create feature matrix using CountVectorizer
        
        Parameters:
        max_features (int): Maximum number of features
        min_df (int): Minimum document frequency
        max_df (float): Maximum document frequency
        """
        print("Creating feature matrix...")
        
        # Get Bengali stopwords
        stopwords = self.create_bengali_stopwords()
        
        # Initialize vectorizer
        self.vectorizer = CountVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            stop_words=stopwords,
            token_pattern=r'[\u0980-\u09FF]+',  # Bengali character pattern
            lowercase=True
        )
        
        # Fit and transform
        self.feature_matrix = self.vectorizer.fit_transform(self.processed_texts)
        
        print(f"Feature matrix shape: {self.feature_matrix.shape}")
        return self.feature_matrix
    
    def find_optimal_topics(self, topic_range=range(2, 21), cv_folds=3):
        """
        Find optimal number of topics using perplexity and log-likelihood
        
        Parameters:
        topic_range (range): Range of topics to test
        cv_folds (int): Number of cross-validation folds
        
        Returns:
        dict: Results with perplexity scores
        """
        print("Finding optimal number of topics...")
        
        perplexities = []
        log_likelihoods = []
        
        for n_topics in topic_range:
            print(f"Testing {n_topics} topics...")
            
            lda = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=10,
                learning_method='online',
                learning_offset=50.0
            )
            
            lda.fit(self.feature_matrix)
            perplexity = lda.perplexity(self.feature_matrix)
            log_likelihood = lda.score(self.feature_matrix)
            
            perplexities.append(perplexity)
            log_likelihoods.append(log_likelihood)
        
        # Plot results
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        ax1.plot(topic_range, perplexities, 'bo-')
        ax1.set_xlabel('Number of Topics')
        ax1.set_ylabel('Perplexity')
        ax1.set_title('LDA Perplexity Score')
        ax1.grid(True)
        
        ax2.plot(topic_range, log_likelihoods, 'ro-')
        ax2.set_xlabel('Number of Topics')
        ax2.set_ylabel('Log Likelihood')
        ax2.set_title('LDA Log Likelihood')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig("LDA_PPL.png")
        
        return {
            'topics': list(topic_range),
            'perplexities': perplexities,
            'log_likelihoods': log_likelihoods
        }
    
    def train_lda_model(self, n_topics=10, max_iter=20):
        """
        Train LDA model
        
        Parameters:
        n_topics (int): Number of topics
        max_iter (int): Maximum iterations
        """
        print(f"Training LDA model with {n_topics} topics...")
        
        self.lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=max_iter,
            learning_method='online',
            learning_offset=50.0,
            doc_topic_prior=0.1,
            topic_word_prior=0.01
        )
        
        self.lda_model.fit(self.feature_matrix)
        print("LDA model training completed!")
        
        return self.lda_model
    
    def get_topic_words(self, n_words=10):
        """
        Get top words for each topic
        
        Parameters:
        n_words (int): Number of words per topic
        
        Returns:
        dict: Topics with their top words
        """
        if self.lda_model is None:
            raise ValueError("LDA model not trained yet!")
        
        feature_names = self.vectorizer.get_feature_names_out()
        topic_words = {}
        
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_words_idx = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_words_idx]
            topic_words[f'Topic {topic_idx + 1}'] = top_words
        
        return topic_words
    
    def display_topics(self, n_words=10):
        """
        Display topics with their top words
        
        Parameters:
        n_words (int): Number of words per topic
        """
        topic_words = self.get_topic_words(n_words)
        
        print("\n" + "="*50)
        print("DISCOVERED TOPICS")
        print("="*50)
        
        for topic, words in topic_words.items():
            print(f"\n{topic}:")
            print(", ".join(words))
        
        return topic_words
    
    def get_document_topics(self):
        """
        Get topic distribution for each document
        
        Returns:
        pandas.DataFrame: Document-topic probabilities
        """
        if self.lda_model is None:
            raise ValueError("LDA model not trained yet!")
        
        doc_topic_probs = self.lda_model.transform(self.feature_matrix)
        
        # Create column names
        topic_columns = [f'Topic_{i+1}' for i in range(self.lda_model.n_components)]
        
        # Create dataframe
        doc_topics_df = pd.DataFrame(doc_topic_probs, columns=topic_columns)
        
        # Add dominant topic
        doc_topics_df['Dominant_Topic'] = doc_topics_df.iloc[:, :-1].idxmax(axis=1)
        doc_topics_df['Max_Probability'] = doc_topics_df.iloc[:, :-2].max(axis=1)
        
        return doc_topics_df
    
    def create_topic_wordcloud(self, topic_idx, max_words=50):
        """
        Create word cloud for a specific topic
        
        Parameters:
        topic_idx (int): Topic index (0-based)
        max_words (int): Maximum words in word cloud
        """
        if self.lda_model is None:
            raise ValueError("LDA model not trained yet!")
        
        feature_names = self.vectorizer.get_feature_names_out()
        topic = self.lda_model.components_[topic_idx]
        
        # Create word frequency dictionary
        word_freq = {}
        for i, freq in enumerate(topic):
            if freq > 0:
                word_freq[feature_names[i]] = freq
        
        # Create word cloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=max_words,
            font_path="ShohidShafkatSamir/Unicode/Li Shohid Shafkat Samir Unicode.ttf"  # You might need to specify Bengali font path
        ).generate_from_frequencies(word_freq)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'Topic {topic_idx + 1} Word Cloud', fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def analyze_topic_distribution(self):
        """
        Analyze and visualize topic distribution across documents
        """
        doc_topics_df = self.get_document_topics()
        
        # Count documents per dominant topic
        topic_counts = doc_topics_df['Dominant_Topic'].value_counts().sort_index()
        
        # Create visualization
        plt.figure(figsize=(12, 6))
        
        # Bar plot of topic distribution
        plt.subplot(1, 2, 1)
        topic_counts.plot(kind='bar')
        plt.title('Document Distribution Across Topics')
        plt.xlabel('Topics')
        plt.ylabel('Number of Documents')
        plt.xticks(rotation=45)
        
        # Heatmap of topic probabilities
        plt.subplot(1, 2, 2)
        topic_prob_matrix = doc_topics_df.iloc[:, :-2].T
        sns.heatmap(topic_prob_matrix.iloc[:, :50], cmap='YlOrRd', cbar=True)
        plt.title('Topic Probability Heatmap (First 50 docs)')
        plt.xlabel('Documents')
        plt.ylabel('Topics')
        
        plt.tight_layout()
        plt.show()
        
        return doc_topics_df
    
    def save_results(self, filepath_prefix='lda_results'):
        """
        Save LDA results to files
        
        Parameters:
        filepath_prefix (str): Prefix for output files
        """
        # Save topic words
        topic_words = self.get_topic_words(20)
        topics_df = pd.DataFrame.from_dict(topic_words, orient='index').T
        topics_df.to_csv(f'{filepath_prefix}_topics.csv', index=False)
        
        # Save document-topic probabilities
        doc_topics_df = self.get_document_topics()
        doc_topics_df.to_csv(f'{filepath_prefix}_document_topics.csv', index=False)
        
        print(f"Results saved:")
        print(f"- Topics: {filepath_prefix}_topics.csv")
        print(f"- Document topics: {filepath_prefix}_document_topics.csv")

def main():
    """
    Main function to run the LDA topic modeling pipeline
    """
    # Load your data (replace with your actual data loading)
    df = pd.read_csv('recording_transcripts.csv')
    
    # For demonstration, create sample data
    # Replace this with your actual dataframe
    # sample_data = {
    #     'transcript': [
    #         'আমি ভালো আছি আপনি কেমন আছেন',
    #         'আজকে আবহাওয়া খুব সুন্দর',
    #         'আমাদের অফিসে নতুন প্রকল্প শুরু হয়েছে',
    #         'বাজারে দাম অনেক বেড়ে গেছে',
    #         'ডাক্তারের সাথে দেখা করতে হবে'
    #     ] * 600  # Simulate 3k rows
    # }
    # df = pd.DataFrame(sample_data)
    
    print(f"Loaded {len(df)} transcripts")
    
    # Initialize LDA topic modeling
    lda_analyzer = BengaliLDATopicModeling(df, text_column='raw_transcript')
    
    # Step 1: Preprocess data
    processed_texts = lda_analyzer.preprocess_data()
    
    # Step 2: Create feature matrix
    feature_matrix = lda_analyzer.create_feature_matrix(max_features=500, min_df=2)
    
    # Step 3: Find optimal number of topics (optional)
    print("\nFinding optimal number of topics...")
    topic_results = lda_analyzer.find_optimal_topics(topic_range=range(5, 16))
    
    # Step 4: Train LDA model
    n_topics = 8  # Choose based on the optimal topics analysis
    lda_model = lda_analyzer.train_lda_model(n_topics=n_topics)
    
    # Step 5: Display topics
    topic_words = lda_analyzer.display_topics(n_words=15)
    
    # Step 6: Analyze topic distribution
    doc_topics_df = lda_analyzer.analyze_topic_distribution()
    
    # Step 7: Create word clouds for first few topics
    for i in range(min(3, n_topics)):
        lda_analyzer.create_topic_wordcloud(i)
    
    # Step 8: Save results
    lda_analyzer.save_results('bengali_call_transcripts_lda')
    
    print("\nLDA Topic Modeling completed!")
    print("Check the generated CSV files for detailed results.")

if __name__ == "__main__":
    main()