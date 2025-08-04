import nltk
from nltk.tokenize import word_tokenize

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('punkt')
    # nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger')

def pos_tag_bengali(text):
    """
    Simple POS tagging for Bengali text
    """
    # Tokenize the text
    tokens = word_tokenize(text, language="bengali")
    
    # POS tag the tokens
    pos_tags = nltk.pos_tag(tokens)
    
    return pos_tags

def main():
    # Example Bengali text
    bengali_text = "আমি বাংলা ভাষা পছন্দ করি।"
    
    # Get POS tags
    tagged_words = pos_tag_bengali(bengali_text)
    
    # Print results
    print("Text:", bengali_text)
    print("\nPOS Tags:")
    for word, tag in tagged_words:
        print(f"{word}: {tag}")

if __name__ == "__main__":
    main()