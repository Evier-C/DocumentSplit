from sklearn.metrics.pairwise import cosine_similarity
import os, glob
import tiktoken
from openai import OpenAI
client = OpenAI()
embedding_model = "text-embedding-3-small"
import numpy as np

def save_embeddings(filename, embeddings):
    np.save(filename, embeddings)

def cosine_sim(vec1, vec2):
    return cosine_similarity([vec1], [vec2])[0][0]

def get_embedding(text, model=embedding_model):
    text = text.replace("\n", " ")
    return client.embeddings.create(input = [text], model=model).data[0].embedding

def chunking(text, chunk_size = 500):
    words = text.split()
    chunks = []
    id_mp = {}
    current_chunk = []
    current_length = 0
    chunk_id = 0
    
    for word in words:
        if current_length + len(word) + 1 <= chunk_size:
            current_chunk.append(word)
            current_length += len(word) + 1
        else:
            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append(chunk_text)
                id_mp[chunk_text] = chunk_id
                chunk_id += 1
            current_chunk = [word]
            current_length = len(word)
    
    if current_chunk:
        chunk_text = ' '.join(current_chunk)
        chunks.append(chunk_text)
        id_mp[chunk_text] = chunk_id
    
    return chunks

def load_embeddings(filename):
    return np.load(filename, allow_pickle=True).item()

def build_embeddings(file_path, text, chunk_size = 500):
    embeddings = {}
    i = 0
    chunks = chunking(text, chunk_size)
    for chunk in chunks:
        print(i, len(chunks))
        if chunk not in embeddings:
            embeddings[chunk] = get_embedding(chunk)
        i += 1

    save_embeddings(file_path, embeddings)

def retrieval(file_path, text, question, percentage): 
    try:
        # Load existing embeddings
        embeddings = load_embeddings(file_path)
        print('Embeddings found!')
        exist = True
    except FileNotFoundError:
        print('Embedding not found!')
        embeddings = {}
    
    question_embedding = get_embedding(question) 
        
    # Compute embeddings and similarity scores for each sentence
    similarity_scores = {}
    i = 0
    chunks = chunking(text, chunk_size)
    for chunk in chunks:
        print(i, len(chunks))
        if chunk not in embeddings:
            embeddings[chunk] = get_embedding(chunk)
        chunk_embedding = embeddings[chunk]
        similarity = cosine_sim(question_embedding, chunk_embedding)
        similarity_scores[chunk] = similarity
        i += 1

    # Save updated embeddings
    if not exist:
        save_embeddings(file_path, embeddings)


def read_files_from_folder(folder_path):
    files = []
    for file_path in glob.glob(os.path.join(folder_path, "*")):
        if os.path.isfile(file_path):
            filename = os.path.basename(file_path)
            files.append({
                'filename': filename,
                'full_path': file_path
            })
    return files

def estimate_tokens(text, model="gpt-4o-mini"):
    encoder = tiktoken.encoding_for_model(model)  # Get the tokenizer for the specific model
    tokens = encoder.encode(text)  # Encode text into tokens
    return len(tokens)


if __name__ == "__main__":
    folder = '/Users/yiminglin/Documents/Codebase/LSF/out/financebench_raw_txt/'
    files = read_files_from_folder(folder)

    cnt = 0

    for i, file_info in enumerate(files):
        file_path = file_info['full_path']
        file_name = file_info['filename']
        text = open(file_path, 'r').read()
        file_size = estimate_tokens(text)
        #build_embeddings(file_path, text)
        if file_size > 128000:
            cnt += 1
            print(file_size)
         
    print(cnt)