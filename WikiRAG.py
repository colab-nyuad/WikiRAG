import os
import uuid
from langchain_core.documents import Document
import tqdm
import random
import pickle
import redis
import csv
import json
import hashlib
from scipy.stats import entropy
from collections import Counter
import numpy as np

random.seed(1234)

####
import argparse
# Set up argument parser
parser = argparse.ArgumentParser(description="Program to process model predictions.")

# Add arguments with defaults
parser.add_argument("--backend", type=str, default="ollama", help="Backend to use (e.g., ollama, openai)")
parser.add_argument("--model_param", type=str, default="qwen2.5:7b", help="Model parameter (e.g., qwen2.5:32b, llama3.1:8b)")
parser.add_argument("--TOPK", type=int, default=5, help="How many subjects to consider")
parser.add_argument("--TOPS", type=int, default=5, help="Number of Splits to retrieve")
parser.add_argument("--TOPC", type=int, default=5, help="Self Consistency Parameter")
parser.add_argument("--TEMP", type=float, default=0.5, help="How many subjects to consider")
parser.add_argument("--mode", type=str, default="Forward", help="Mode to use (e.g., Forward, Backward)")
parser.add_argument("--debug", action="store_true",  help="Enable debug mode with more prints")                
parser.add_argument("--refresh", action="store_true",  help="Enable refresh cache")                

# Parse arguments
args = parser.parse_args()
########################
# Use the parsed arguments
backend = args.backend
model_param = args.model_param
TOPK = args.TOPK
TOPS = args.TOPS
TOPC = args.TOPC
TEMP = args.TEMP
mode = args.mode
debug = args.debug

########################
print(f"Configuration --- Backend={backend}, Model={model_param}, Mode={mode}, KGC=MERGER")
print(f"Configuration --- Top-K={TOPK}, Top-S={TOPS}, Top-C={TOPC}, Temp={TEMP}, debug = {debug}, refresh = {args.refresh}")
########################



def load_wikidata_entities(file_path):
  """
  Loads a Wikidata entity file into a dictionary where keys are QIDs and values are text descriptions.
  Args:
    file_path: Path to the Wikidata entity file.

  Returns:
    A dictionary mapping QIDs to text descriptions.
  """
  entity_dict = {}
  with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
      parts = line.strip().split('\t')
      qid = parts[0]
      text = parts[1]  # Take the second field as text
      entity_dict[qid] = text
  return entity_dict

# Example usage:
file_path = "./data/Wikidata5M-RE_entity.txt"
wikidata_entities_description = load_wikidata_entities(file_path)
print("Total Entity Descriptions:", len(wikidata_entities_description))

#updaters
with open("./labels/corrected_label.pkl", "rb") as f:
    elabel_corr = pickle.load(f)
with open("./labels/corrected_desc.pkl", "rb") as f:
    elabel_desc = pickle.load(f)

def read_wikidata_labels(file_path):
    """
    Read a tab-separated file and create a dictionary of Wikidata relations.

    :param file_path: Path to the tab-separated file
    :return: Dictionary mapping Wikidata property codes to their descriptions
    """
    plabel = {}

    with open(file_path, 'r', encoding='utf-8') as tsv_file:
        for line in tsv_file:
            # Split the line by tabs
            parts = line.strip().split('\t')

            # Ensure there are at least two parts (property code and description)
            if len(parts) >= 2:
                # Use the first two parts: property code and description
                plabel[parts[0]] = parts[1]

    return plabel

# Example usage
wikidata5m_relation_file = './data/Wikidata5M-RE_relation.txt'
wikidata5m_entity_file = './data/Wikidata5M-RE_entity.txt'
plabel = read_wikidata_labels(wikidata5m_relation_file)
elabel = read_wikidata_labels(wikidata5m_entity_file)

elabel.update(elabel_corr)
wikidata_entities_description.update(elabel_desc)


# Connect to Redis
redis_cache = redis.StrictRedis(host='localhost', port=6379, decode_responses=True)
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", model_kwargs = {'device': 'cuda:0'})

from langchain_milvus import Milvus

# The easiest way is to use Milvus Lite where everything is stored in a local file.
# If you have a Milvus server you can use the server URI such as "http://localhost:19530".
URI = os.getenv("MILVUS_URI", "http://localhost:19530")

# Connect to Milvus server
vector_store = Milvus(
    embedding_function=embeddings,
    connection_args={"uri": URI},  # Connect to the running Milvus server
    auto_id=True
)


import ollama
from openai import OpenAI

# Initialize API clients - use environment variables for API keys
oclient = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
)
from groq import Groq

gclient = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
)

lclient = OpenAI(
    api_key=os.getenv("LAMBDA_API_KEY"),
    base_url="https://api.lambdalabs.com/v1",
)


def run(prompt, executor = "openai", temp=0.0):
    if executor == "ollama":
        response = ollama.generate(
            model=model_param,
            prompt=json.dumps([
                {"role": "system", "content": "You are a helpful knowledge graph completion assistant."},
                {"role": "user", "content": prompt},
            ]),
            options={'temperature': temp}
        )
        summary = response['response']
        return summary
    if executor == "openai":
        response = oclient.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful knowledge graph completion assistant."},
                {"role": "user", "content": prompt},
            ]
        )
        summary = response.choices[0].message.content.strip()
        return summary
    if executor == "lambda":
        response = lclient.chat.completions.create(
            model=model_param,
            messages=[
                {"role": "system", "content": "You are a helpful knowledge graph completion assistant."},
                {"role": "user", "content": prompt},
            ]
        )
        summary = response.choices[0].message.content.strip()
        return summary
    if executor == "groq":
        response = gclient.chat.completions.create(
            model=model_param,
            messages=[
                {"role": "system", "content": "You are a helpful knowledge graph completion assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature = temp
        )
        summary = response.choices[0].message.content.strip()
        return summary


def summarize_subject_contexts_Prompt_QQQ(subject, object_, subject_context, object_context, predicate, topic_qid, candidate_qid, qqq):
    """Generate a summary for a given subject and context."""

    prompt = (
        f"From the Input Contexts, extract key factual details that can explicitly determine if the the following claim is true or false:"# '{predicate}' relationship between {subject} and {object_}. "
        f"\nClaim: {qqq}\n\n"
        f"### Input Contexts ###"
        #f"\nSubject: {subject}"
        f"\nSubject Context: {subject_context}"
        #f"\n\nObject: {object_}"
        f"\nObject Context: {object_context}"
        f"\n\n### Instructions ###"
        #f"\n1. Extract key factual information from the subject context that might relate to {object_}."
        #f"\n1. Infer factual information that might indicate that this triple is true: ({subject}, {predicate}, {object_})."
        f"\n- If the claim is true, respond with text excerpts that **clearly and overwhelmingly support the claim** from the input contexts. "
        #f"\n- Do not consider paraphrased content or related but non-confirming details."
        f"\n- If the claim is false, or no explicit evidence exists, respond with 'Insufficient Information'."
        f"\n**Note** Do not provide explanation or conclusion."
        #f"\n- If there is an explicit evidence, respond with the specific evidence only." 
        #f"\n- If there is no explicit evidence, respond with: Insufficient Information. (Without any explanation.)"
    )
    return redis_cache_get_or_set(redis_cache, prompt, backend, model_param)

def summarize_subject_contexts_Prompt(subject, object_, subject_context, object_context, predicate, topic_qid, candidate_qid, qqq):
    """Generate a summary for a given subject and context."""

    prompt = (
        f"From the following contexts, extract key factual details that are directly or indirectly relevant to determining a '{predicate}' relationship between {subject} and {object_}. "
        f"\n\n### Input Data ###"
        f"\nSubject: {subject}"
        f"\nSubject Context: {subject_context}"
        f"\n\nObject: {object_}"
        f"\nObject General Description: {object_context}"
        f"\n\n### Task ###"
        f"\n1. Extract key factual information from the subject context that might relate to {object_}."
        f"\n2. Infer factual information that might indicate that this triple is true: ({subject}, {predicate}, {object_})."
        f"\n3. Focus exclusively on extracting hard facts, as well as facts that can be reasonably drawn from the contexts."
        f"\n4. Respond with a **short paragraph synthesis** presenting the facts, without interpretation."
        f"\n5. If there is no evidence, respond with: Insufficient Information."
    )
    return redis_cache_get_or_set(redis_cache, prompt, backend, model_param)


def query_triple(subject, predicate, candidate, subject_id, candidate_id):
    prompt = (
        f"Given the subject '{subject}', the relation '{predicate}', and the  object '{candidate}', "
        f"generate a question to validate whether the object is the correct object for this triple."
        f"\n**Additional information: "
        f"\nSubject description: {wikidata_entities_description.get(subject_id,subject)} "
        f"\nObject description: {wikidata_entities_description[candidate_id]}"
        f"\n**Instructions**:"
        f"\n- Stricly ensure the question is specific, clear, and short.\n"
        f"\n- Stricly ensure the question contains both the subject and object mentions.\n"
        f"\n- Use the additional information **striclty** to disambiguate the entity types. Do not include any of it in the question."
    )
    return redis_cache_get_or_set(redis_cache, prompt, backend, model_param)


def decision_tail_Prompt(subject, predicate, candidates, p_qid, default, temp, it):
    """
    Generates a prompt to select strictly one candidate to complete the triple (s, p, o).

    Args:
        subject (str): The subject of the triple.
        predicate (str): The predicate of the triple.
        candidates (dict): A dictionary where keys are candidate IDs (qid) and values are strings in the format "Title: context".

    Returns:
        str: The generated prompt.
    """
    prompt = f"**Decision-Making Task**\n\n"
    prompt += f"You are provided with the following information: a subject, a predicate, and candidates to fill the role of the object. Each candidate comes with a title, an ID, and a context to help you evaluate their relevance.\n\n"
    prompt += f"Your task is to carefully consider the information provided for all candidates and select **strictly one candidate** that best completes the triple `({subject}, {predicate}, **Title**)`.\n"
    prompt += f"Respond strictly with **only the QID** of your selected candidate.\n\n"
    prompt += f"### Information Provided:\n\n"
    examples = '|'.join([elabel.get(t, "") for t in top_frequent_examples(ex_po_pid, p_qid)])
    #for qid, description in random.sample(list(candidates.items()), len(candidates)):
    for qid, description in candidates.items():
        title, context = description.split(":", 1)
        prompt += f"***Candidate {qid}***\n"
        prompt += f"   - **Title**: {title.strip()}\n"
        prompt += f"   - **ID**: {qid}\n"
        prompt += f"   - **Context**: {context.strip()}\n\n"

    prompt += "---\n\n"
    prompt += f"**Instructions**:\n"
    prompt += f"- Analyze the titles, IDs, and contexts for all candidates.\n"
    prompt += f"- Strictly select the candidate whose **title** format aligns with the structure of the provided examples: ({examples}).\n"
    prompt += f"- Respond with **only the QID** of the chosen candidate.\n\n"
    prompt += f"**Note**: Choosing multiple candidates or failing to select one will result in an incomplete task. Be decisive and deliberate in your selection."
    """
    print("-=-=-=-=-=-=-=-=-=-=-=-=-")
    print(prompt)
    print()
    """
    #print(examples)
    return redis_cache_get_or_set(redis_cache, prompt, backend, model_param, temp, it)

def decision_head_Prompt(object_, predicate, candidates, p_qid, default, temp, it):
    """
    Generates a prompt to select strictly one candidate to complete the triple (s, p, o) with subject as the missing element.

    Args:
        predicate (str): The predicate of the triple.
        obj (str): The object of the triple.
        candidates (dict): A dictionary where keys are candidate IDs (qid) and values are strings in the format "Title: context".

    Returns:
        str: The generated prompt.
    """
    prompt = f"**Decision-Making Task**\n\n"
    prompt += f"You are provided with the following information: a predicate, an object, and candidates to fill the role of the subject. Each candidate comes with a title, an ID, and a context to help you evaluate their relevance.\n\n"
    prompt += f"Your task is to carefully consider the information provided for all candidates and select **strictly one candidate** that best completes the triple `(**Title**, {predicate}, {object_})`.\n"
    prompt += f"Respond strictly with **only the QID** of your selected candidate.\n\n"
    prompt += f"### Information Provided:\n\n"
    examples = '|'.join([elabel.get(t, "") for t in top_frequent_examples(ex_po_pid, p_qid)])
    #for qid, description in random.sample(list(candidates.items()), len(candidates)):
    for qid, description in candidates.items():
        title, context = description.split(":", 1)
        prompt += f"***Candidate {qid}***\n"
        prompt += f"   - **Title**: {title.strip()}\n"
        prompt += f"   - **ID**: {qid}\n"
        prompt += f"   - **Context**: {context.strip()}\n\n"

    prompt += "---\n\n"
    prompt += f"**Instructions**:\n"
    prompt += f"- Analyze the titles, IDs, and contexts for all candidates.\n"
    prompt += f"- Strictly select the candidate whose **title** format aligns with the structure of the provided examples: ({examples}).\n"
    prompt += f"- Respond with **only the QID** of the chosen candidate.\n\n"
    prompt += f"**Note**: Choosing multiple candidates or failing to select one will result in an incomplete task. Be decisive and deliberate in your selection."
    """
    print("-=-=-=-=-=-=-=-=-=-=-=-=-")
    print(prompt)
    print()
    """
    return redis_cache_get_or_set(redis_cache, prompt, backend, model_param, temp, it)

def query_fact_check_Prompt(mode, topic_label, p_label, candidate_label, topic_id, candidate_id):
    if mode == "Backward":
        return query_triple(candidate_label, p_label, topic_label, topic_id, candidate_id)
    return query_triple(topic_label, p_label, candidate_label, topic_id, candidate_id)

def decision_Prompt(mode, topic_label, p_label, SC, p_qid, default, temp, it):
    if mode == "Backward":
        return decision_head_Prompt(topic_label, p_label, SC, p_qid, default, temp, it)
    return decision_tail_Prompt(topic_label, p_label, SC, p_qid, default, temp, it)

##############
##############
def redis_cache_get_or_set(redis_cache, prompt, backend, model_param, temp = 0.0, it = 0):
    # Generate a short, unique key for this prompt using a hash
    prompt_hash = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    # Combine backend name with the hash for clarity (optional)
    if (model_param == "llama3.3-70b-instruct-fp8") and (backend == "lambda"):
        model_param_ = "llama-3.3-70b-versatile"
        backend_ = "groq"
    else:
        model_param_ = model_param
        backend_ = backend
    refresh = args.refresh
    if it == 0 and temp==0.0:
        key = f"{backend_}:{model_param_}: {prompt_hash}"
    else:
        key = f"{backend_}:{model_param_}:{it}:{temp}: {prompt_hash}"
    if not refresh and redis_cache.exists(key):
        #print("[[CACHE HIT]]", refresh)
        return redis_cache.get(key)
    #print("[[CACHE MISS]]")
    # Cache miss: get the value from run()
    try:
        value = run(prompt, executor=backend, temp = temp)
    except:
        print("Error on Key:", key)
        return "Empty"
    redis_cache.set(key, value)
    return value

def get_context(qid, fallback_description, fact_check, tops):
    MIN_CONTEXT_LENGTH = 10
    try:
        results = vector_store.similarity_search_with_score(fact_check, k=tops, expr=f'qid == "{qid}"')
    except Exception as e:
        results = []
        print(f"Error querying vector store: {e}")
    
    context = "\n".join([result[0].page_content for result in results]).strip()
    if len(context) < MIN_CONTEXT_LENGTH:
        context = fallback_description.get(qid, "")
    return context

def read_triples_from_file(file_path):
    """Read triples from a tab-separated file."""
    triples = []
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                triples.append(tuple(parts))
    return triples
file_path = "./data/Wikidata5M-RE_transductive_test.txt"
triples = read_triples_from_file(file_path)
print("Number of Test Triples:", len(triples))

file_path = "./data/Wikidata5M-RE_transductive_train.txt"
ex_triples = read_triples_from_file(file_path)

ex_po_pid = {}
ex_ps_pid = {}

for s, p, o in ex_triples:
    # Create or update ex_po_pid
    if p not in ex_po_pid:
        ex_po_pid[p] = []   # Initialize the list if key doesn't exist
    ex_po_pid[p].append(o)  # Append only if < 3 elements

    # Create or update ex_ps_pid
    if p not in ex_ps_pid:
        ex_ps_pid[p] = []   # Initialize the list if key doesn't exist
    ex_ps_pid[p].append(s)  # Append the subject to the property
    
print("Number of properties in ex_po_pid:", len(ex_po_pid))
print("Number of properties in ex_ps_pid:", len(ex_ps_pid))



from collections import Counter

# Transform each list into a dictionary of probabilities
obj_prior = {}
for key, value_list in ex_po_pid.items():
    total_count = len(value_list)
    obj_prior[key] = {item: count / total_count for item, count in Counter(value_list).items()}

# Calculate the subject prior
sub_prior = {}
for key, value_list in ex_ps_pid.items():
    total_count = len(value_list)
    sub_prior[key] = {item: count / total_count for item, count in Counter(value_list).items()}


def top_frequent_examples(ex_po_pid, key, n=5):
    if key in ex_po_pid and ex_po_pid[key]:
        # Count the occurrences of each item in the list
        counter = Counter(ex_po_pid[key])
        # Get the n most common items (sorted by frequency in descending order)
        most_common_items = counter.most_common(n)
        # Return only the items, excluding their counts
        return [item for item, count in most_common_items]
    else:
        # Return an empty list if the key doesn't exist or the list is empty
        return []

def sample_random_examples(ex_po_pid, key, n=5):
    # Check if the key exists and has enough elements to sample
    if key in ex_po_pid and len(ex_po_pid[key]) >= n:
        return random.sample(list(ex_po_pid[key]), n)  # Convert the set to a list
    elif key in ex_po_pid:
        # If there are fewer than n elements, return all available elements
        return list(ex_po_pid[key])
    else:
        # If the key doesn't exist, return an empty list
        return []
        
def majority_vote(items):
    # Count the frequency of each item
    counts = Counter(items)
    # Find the maximum frequency
    max_count = max(counts.values(), default=0)
    # Check if any item has a majority
    candidates = [item for item, count in counts.items() if count == max_count]
    
    # If there is exactly one candidate, return it; otherwise, return None
    return candidates[0] if len(candidates) == 1 else None
    
def load_predictions(mode, KGC):
    # Determine the file prefix based on KGC variable
    prefix = KGC
    # Determine the file suffix based on mode variable
    suffix = "HEADS" if mode == "Backward" else "TAILS"

    # Construct the file path
    file_path = f"./predictions/{prefix}_{suffix}_TOP100.pkl"
    try:
        # Load the pickled dictionary
        with open(file_path, "rb") as file:
            predicted = pickle.load(file)
        return predicted
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except Exception as e:
        print(f"An error occurred while loading the file: {e}")
        return None


def find_common_lowest_index(A, B):
    index_map = {}
    # Store the indices of elements in both lists
    for i, item in enumerate(A):
        if item in index_map:
            index_map[item] = min(index_map[item], i)
        else:
            index_map[item] = i

    for i, item in enumerate(B):
        if item in index_map:
            index_map[item] = min(index_map[item], i)
        else:
            index_map[item] = i

    # Find common items
    common_items = set(A) & set(B)
    if not common_items:
        return None  # No common items

    # Get the common item with the lowest index
    min_index_item = min(common_items, key=lambda x: index_map[x])

    return min_index_item
    
########################
predictedA = load_predictions(mode, 'WD_KGE')
predictedB = load_predictions(mode, 'WD_SIMKGC')
predicted = {}
# Iterate over the matching keys
"""
for key in predictedA:
    firstA = predictedA[key][0]
    firstB = predictedB[key][0]
    # Apply the logic
    if mode == "Backward":
        predicted[key] = [firstA] if firstA == firstB else [firstA, firstB]
    else:
        predicted[key] = [firstA] if firstA == firstB else [firstB, firstA]
"""
for key in predictedA:
    firstA = predictedA[key][:args.TOPK]
    firstB = predictedB[key][:args.TOPK]
    if mode == "Backward":
        predicted[key] = list(dict.fromkeys(firstA + firstB))
    else:
        predicted[key] = list(dict.fromkeys(firstB + firstA))

TOPK = args.TOPK*2

#total = len(triples)
cnt = 0
summ_cnt = 0
summ3_cnt = 0
summ10_cnt = 0
mv_cnt = 0
greedy_cnt = 0
KGE = 0
KGETOPK= 0
MISSED = 0
FP = 0
unsolvable = 0
SCMISSED = 0
SCWrong = 0

#######################
random.shuffle(triples)
#sampled_list = random.sample(triples, 1000)
for triple_count, triple in list(enumerate(triples, start=1)):
    corr_kge = False
    corr_llm = False
    hq, rq, tq = triple
    topic_qid, target_qid = (tq, hq) if mode == "Backward" else (hq, tq)
    p_qid = rq
    KGC_select = predicted[triple][0]

    p_label = plabel[rq]
    topic_label = elabel[topic_qid]
    target_label = elabel[target_qid]
    cnt +=1
    
    ## Collecting data about the baseline
    if target_qid == predicted[triple][0]: # Hits@1
        #continue
        corr_kge = True
        KGE+=1
    if target_qid in predicted[triple][:TOPK]: #Hits@K
        KGETOPK+=1
    else:
        # If not in top K, it's useless to continue, update the stats and move on.
        unsolvable+=1
        if debug:
            print("BAD KGE prediction!!")
            print()
            print(f"{cnt}: SCC: {summ_cnt/cnt:.4f}, MV: {mv_cnt/cnt:.4f}, Greedy: {greedy_cnt/cnt:.4f}, KGC: {KGE/cnt:.4f}, KGE{TOPK}: {KGETOPK/cnt:.4f}, Correct KGC: False, SCC:{SCWrong}, Entropy: 1, IMPOSSIBLE: {unsolvable}")
            print('========================================================================')
        
        continue
    # The candidate is in TopK!
    print(f"[Example: {triple_count}] {topic_label} ----> {p_label} ----> {target_label} ::: Mode: {mode}")
    print(triple)

    SCALL = {}

    if len(predicted[triple]) > 1:
        print("Well, I need to disambiguate 🥲")
        print(predicted[triple])
        print(predictedA[triple][0], predictedB[triple][0])
        # Generate a summary for the TOPK candidates provided by the KGC
        for candidate_number, (candidate_qid) in enumerate(predicted[triple][:TOPK], start = 1):
            if candidate_qid not in elabel:
                continue
            candidate_label = elabel[candidate_qid]
            print("======******============******======")
            print(f"({candidate_number}) Examine: ", candidate_label, " Correct is:", target_label)
            print("======******============******======")
            fact_check = query_fact_check_Prompt(mode, topic_label, p_label, candidate_label, topic_qid, candidate_qid)##PROMPT
    
    
            print("+------------------------------------")
            print("| Retrieval Question: ", fact_check)
            print("+------------------------------------")
    
            
            if mode == 'Forward':
                topic_ctx = get_context(topic_qid, wikidata_entities_description, fact_check, TOPS)
                candidate_ctx = wikidata_entities_description.get(candidate_qid, "")
            else:
                candidate_ctx = get_context(candidate_qid, wikidata_entities_description, fact_check, TOPS)
                topic_ctx = wikidata_entities_description.get(topic_qid, "")
    
            if debug:
                print('****MILVUS***')
                print(f"Context Subject {topic_label}:\n", topic_ctx)
                print('*************')
                print(f"Context Object {candidate_label}:\n", candidate_ctx)
                print('*************')
            # Step 1: Generate summary
            if mode == 'Forward':
                summary = summarize_subject_contexts_Prompt(topic_label, candidate_label, topic_ctx, candidate_ctx, p_label, topic_qid, candidate_qid, fact_check) ##PROMPT
            else:
                summary = summarize_subject_contexts_Prompt(candidate_label, topic_label, candidate_ctx, topic_ctx, p_label, topic_qid, candidate_qid, fact_check) ##PROMPT
            #print('*******\n')
            if True:
                print("Evidence:\n", summary)
            #print('*******\n')
    
            if "Insufficient Information" not in summary:
                SCALL[candidate_qid] = candidate_label+": "+summary
    else:
        print("No need to disambiguate 🥳")
    # Repeat the decision TOPC times for self consistency
    items = []
    if len(SCALL) > 0:
        for si in range(TOPC):
            #decision = decision_Prompt(mode, topic_label, p_label, SCALL, p_qid, temp = TEMP, it = si) ##PROMPT
            decision = decision_Prompt(mode, topic_label, p_label, SCALL, p_qid, predicted[triple][0], temp = TEMP, it = si) ##PROMPT
            items.append(decision)
            print(f"Decision: {decision} = {elabel.get(decision, 'NOLABEL')}")
    else:
        items.append(predicted[triple][0])
    
    print("Decision time!🙈🙈🙈")
    print("Default:", KGC_select, elabel.get(KGC_select, ""), "Num candidates:", len(SCALL))
    
    # Disagreement
    # Compute frequencies
    freq = Counter(items)
    proportions = np.array(list(freq.values())) / len(items)
    # Compute entropy
    H = entropy(proportions, base=2)  # Base 2 for information entropy in bits

    ###########################
    # Greedy Decoding (pick the first path only)
    greedy = items[0]
    if greedy == target_qid:
        greedy_cnt +=1
        
    ###########################
    # Majority Vote decoding
    mv = majority_vote(items)
    if mv == target_qid:
        mv_cnt +=1
    
    ###########################
    # Initialize weighted scores
    weighted_scores = {item: 0 for item in set(items)}
    # Calculate weighted scores based on the priors
    if mode == "Forward":
        for item in items:
            if item in obj_prior[p_qid]:
                weight = obj_prior[p_qid][item]
            else:
                weight = 1 / len(ex_po_pid[p_qid])  # Default weight if not in obj_prior
            weighted_scores[item] += weight
    else:  # Assuming mode == "Backward"
        for item in items:
            if item in sub_prior[p_qid]:
                weight = sub_prior[p_qid][item]
            else:
                weight = 1 / len(ex_ps_pid[p_qid])  # Default weight if not in sub_prior
            weighted_scores[item] += weight

    print("Answers ---->", " | ".join(f"{item}" for item in items), f"\t(Entropy: {H})")
    print("Weights ---->", " | ".join(f"{key}: {value}" for key, value in weighted_scores.items()))
    print("Truth   ---->", f"{target_qid}= {elabel.get(target_qid, 'NOLABEL')}")
    # Determine the winner (item with the highest score)
    #scc = max(weighted_scores, key=weighted_scores.get)
    scw = sorted(weighted_scores, key=weighted_scores.get, reverse=True)
    scw = scw + [item for item in predicted[triple] if item not in scw]
    scc = scw[0]
    print("Final   ---->", f"{scc}= {elabel.get(scc, 'NOLABEL')}")
    corr_rag = False
    if scc == target_qid:
        summ_cnt +=1
        corr_rag = True
        print("Success (SC).🥳🥳🥳")
    else:
        print("Failed Self Consistency (SC).")
        SCWrong+=1
    if target_qid in scw[:3]:
        summ3_cnt +=1
    if target_qid in scw[:10]:
        summ10_cnt +=1
    print()
    print(f"{cnt}: SCC: {summ_cnt/cnt:.4f}, MV: {mv_cnt/cnt:.4f}, Greedy: {greedy_cnt/cnt:.4f}, KGC: {KGE/cnt:.4f}, KGE{TOPK}: {KGETOPK/cnt:.4f}, Correct KGC: {corr_kge}, Correct RAG: {corr_rag}, SCC:{SCWrong}, Entropy: {H}, IMPOSSIBLE: {unsolvable}")
    print(f"{cnt}: SCC3: {summ3_cnt/cnt:.4f}, SCC10: {summ10_cnt/cnt:.4f}")
    print('========================================================================')
    print()
print(f"{cnt}: SCC: {summ_cnt/cnt:.4f}, MV: {mv_cnt/cnt:.4f}, Greedy: {greedy_cnt/cnt:.4f}, KGC: {KGE/cnt:.4f}, KGE{TOPK}: {KGETOPK/cnt:.4f}, SCC:{SCWrong}, IMPOSSIBLE: {unsolvable}")