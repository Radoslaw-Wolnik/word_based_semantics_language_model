# Download small Wikipedia dump
import wikipediaapi

# Specify a real user agent according to https://meta.wikimedia.org/wiki/User-Agent_policy
wiki = wikipediaapi.Wikipedia(
    language='en',
    user_agent='TwoTimePadCrackerBot/0.1 (https://github.com/rados/TwoTimePadCracking)'
)

def build_corpus(output_path, topics):
    with open(output_path, 'w', encoding='utf-8') as f:
        for topic in topics:
            page = wiki.page(topic)
            if page.exists():
                f.write(page.text + "\n\n")

if __name__ == "__main__":
    topics = [
        "Dog", "Cat", "Computer", "Machine",
        "Artificial intelligence", "Learning"
    ]
    build_corpus("wiki_corpus.txt", topics)
