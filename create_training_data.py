import os
import json
import random
import time
import google.generativeai as genai
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import traceback
from datetime import datetime

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "key.json"

MODELS = [
    {"name": "gemini-2.5-pro", "rpm_limit": 100, "rpd_limit": 5000},
    {"name": "gemini-2.5-flash", "rpm_limit": 100, "rpd_limit": 5000},
]

TARGET_SAMPLES = 10000
SAMPLES_PER_REQUEST = 10
NUM_WORKERS = 100
MAX_RETRIES = 1
RETRY_DELAY = 2

ORIGINAL_DATA_PATH = 'data/intent_training_data.jsonl'
SYNTHETIC_DATA_PATH = 'data/synthetic_intent_data.jsonl' #data/synthetic_intent_data_1.jsonl
PROGRESS_FILE = 'data/generation_progress.json'
PROMPT_CONFIG_PATH = 'data/synthetic_data_creation_prompt.json'

file_lock = Lock()

with open(ORIGINAL_DATA_PATH, 'r', encoding='utf-8') as f:
    all_data = [json.loads(line) for line in f if line.strip()]

INTENT_CLASSES = list(set(item['intent'] for item in all_data))
print(f"Identified {len(INTENT_CLASSES)} unique intent classes.")

def load_jsonl_dataset(file_path):
    data = []
    if not os.path.exists(file_path):
        return data
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data

def save_to_jsonl(data, file_path, mode='a'):
    with file_lock:
        with open(file_path, mode, encoding='utf-8') as f:
            if isinstance(data, list):
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            else:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {
        'total_generated': 0,
        'last_model_index': 0,
        'model_usage': {model['name']: 0 for model in MODELS},
        'start_time': datetime.now().isoformat()
    }

def save_progress(progress):
    with file_lock:
        with open(PROGRESS_FILE, 'w') as f:
            json.dump(progress, f, indent=2)

def load_prompt_config():
    with open(PROMPT_CONFIG_PATH, 'r') as f:
        return json.load(f)

def select_random_examples(data, min_n=2, max_n=5):
    """Select random number of examples (between min_n and max_n) from dataset for few-shot learning"""
    if len(data) == 0:
        return []
    n = random.randint(min_n, min(max_n, len(data)))
    return random.sample(data, n)

def create_prompt(config, examples, num_samples):    
    # Build examples string
    examples_str = json.dumps(examples, indent=2, ensure_ascii=False)
    num_examples = len(examples)
    
    prompt = f"""You are an expert Indian legal domain specialist. Generate {num_samples} diverse, realistic legal questions for intent classification training.

CRITICAL OUTPUT FORMAT REQUIREMENT:
You MUST respond with ONLY a valid JSON array. No markdown, no code blocks, no explanations.
Start your response with [ and end with ]

INTENT CLASSES (exactly 15):
{json.dumps(list(config['intent_definitions'].keys()), indent=2)}

INTENT DEFINITIONS:
{json.dumps(config['intent_definitions'], indent=2, ensure_ascii=False)}

GENERATION REQUIREMENTS:
1. Create CHALLENGING and AMBIGUOUS questions that are difficult to classify (NOT simple or obvious)
2. Generate questions that could plausibly belong to multiple intents - make evaluators think carefully
3. Create edge cases and boundary questions between similar intents (e.g., penalties_remedies vs procedure, read_provision vs scope_definition)
4. Include complex multi-part questions that touch on multiple legal aspects
5. Use nuanced legal language that requires deep understanding to classify correctly
6. Distribute questions evenly across ALL 15 intent classes
7. Use ANY relevant Indian Act, statute, code, or regulation - do not limit yourself
8. Include specific section references where appropriate
9. Mix questions: some with act_name and section_ref, some with only act_name, some with neither
10. Ensure each question is unique, realistic, and legally coherent
11. Avoid repetitive patterns or templates
12. Make questions complex enough to require legal expertise to answer AND classify

COMPLEXITY REQUIREMENTS - Create questions that are TRICKY to classify:
- Questions with multiple legal aspects that could fit different intents
- Ambiguous phrasing that requires careful analysis of intent
- Questions where the primary intent is not immediately obvious
- Edge cases between similar intent categories
- Complex compound questions that test classification boundaries
Example: "What is the timeline for filing an appeal and the associated penalties for delay under Section 35?" 
(Could be: procedure, penalties_remedies, or read_provision - requires careful analysis)

MANDATORY OUTPUT FORMAT:
Return ONLY a JSON array with EXACTLY {num_samples} objects.

Each object structure:
{{
  "question": "string - the complete legal question",
  "intent": "string - one of the 15 intent classes",
  "act_name": "string - name of Indian Act (optional, omit key if not applicable)",
  "section_ref": "string - section reference (optional, omit key if not applicable)"
}}

EXAMPLES FROM EXISTING DATASET ({num_examples} examples):
{examples_str}

CRITICAL REMINDERS:
- Return ONLY the JSON array starting with [ and ending with ]
- NO markdown code blocks (no ```)
- NO explanations before or after
- EXACTLY {num_samples} question objects
- Even distribution across all 15 intents
- Use diverse Indian Acts (not limited to common ones)
- Each question must be UNIQUE, COMPLEX, and CHALLENGING to classify
- Create ambiguous/tricky questions that test classification boundaries
- Make questions that require careful thought to determine the correct intent

Generate {num_samples} new CHALLENGING questions now:"""
    
    return prompt

def parse_model_response(response_text):
    try:
        # Remove markdown code blocks if present
        text = response_text.strip()
        
        # Handle various markdown formats
        if text.startswith('```json'):
            text = text[7:]
        elif text.startswith('```'):
            text = text[3:]
        
        if text.endswith('```'):
            text = text[:-3]
        
        text = text.strip()
        
        # Try to find JSON array if response has extra text
        if not text.startswith('['):
            # Look for array start
            array_start = text.find('[')
            if array_start != -1:
                text = text[array_start:]
        
        if not text.endswith(']'):
            # Look for array end
            array_end = text.rfind(']')
            if array_end != -1:
                text = text[:array_end + 1]
        
        # Parse JSON
        data = json.loads(text)
        
        # Validate structure
        if not isinstance(data, list):
            print(f"Error: Response is not a JSON array, got {type(data)}")
            return []
        
        if len(data) == 0:
            print("Error: Received empty array")
            return []
        
        # Validate and clean each item
        valid_data = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                print(f"Warning: Item {idx} is not a dict, skipping")
                continue
            
            if 'question' not in item or 'intent' not in item:
                print(f"Warning: Item {idx} missing required fields, skipping")
                continue
            
            if not isinstance(item['question'], str) or not isinstance(item['intent'], str):
                print(f"Warning: Item {idx} has invalid field types, skipping")
                continue
            
            if item['intent'] not in INTENT_CLASSES:
                print(f"Warning: Item {idx} has invalid intent '{item['intent']}', skipping")
                continue
            
            # Clean and build item
            clean_item = {
                'question': item['question'].strip(),
                'intent': item['intent'].strip()
            }
            
            # Add optional fields only if they exist and have content
            if 'act_name' in item and item['act_name'] and isinstance(item['act_name'], str):
                act_name = item['act_name'].strip()
                if act_name and act_name.lower() not in ['null', 'none', 'n/a', '-']:
                    clean_item['act_name'] = act_name
            
            if 'section_ref' in item and item['section_ref'] and isinstance(item['section_ref'], str):
                section_ref = item['section_ref'].strip()
                if section_ref and section_ref.lower() not in ['null', 'none', 'n/a', '-']:
                    clean_item['section_ref'] = section_ref
            
            valid_data.append(clean_item)
        
        if len(valid_data) != len(data):
            print(f"Note: {len(data) - len(valid_data)} items were filtered out during validation")
        
        return valid_data
    
    except json.JSONDecodeError as e:
        print(f"JSON decode error: {e}")
        print(f"Attempted to parse: {text[:500]}...")
        # Try to extract partial valid JSON
        try:
            # Look for complete objects within the text
            import re
            # Find all complete JSON objects
            objects = re.findall(r'\{[^{}]*"question"[^{}]*\}', text)
            if objects:
                print(f"Found {len(objects)} potential objects, attempting to parse...")
                partial_data = []
                for obj_str in objects:
                    try:
                        obj = json.loads(obj_str)
                        if 'question' in obj and 'intent' in obj:
                            partial_data.append(obj)
                    except:
                        pass
                if partial_data:
                    print(f"Recovered {len(partial_data)} valid objects")
                    return parse_model_response(json.dumps(partial_data))
        except:
            pass
        return []
    except Exception as e:
        print(f"Error parsing response: {e}")
        traceback.print_exc()
        return []

def generate_batch(model_name, prompt, batch_id):
    try:
        print(f"[Batch {batch_id}] Using model: {model_name}")
        
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        
        if not response or not response.text:
            print(f"[Batch {batch_id}] Empty response from model")
            return []
        
        # Parse response
        generated_data = parse_model_response(response.text)
        
        if generated_data:
            print(f"[Batch {batch_id}] Generated {len(generated_data)} valid samples")
        else:
            print(f"[Batch {batch_id}] No valid samples generated")
            print(f"Raw response: {response.text[:300]}")
        
        return generated_data
    
    except Exception as e:
        print(f"[Batch {batch_id}] Error: {e}")
        traceback.print_exc()
        return []

def generate_with_retry(model_name, prompt, batch_id, max_retries=MAX_RETRIES):
    for attempt in range(max_retries):
        try:
            result = generate_batch(model_name, prompt, batch_id)
            if result:
                return result
            
            if attempt < max_retries - 1:
                wait_time = RETRY_DELAY * (attempt + 1)
                print(f"[Batch {batch_id}] Retry {attempt + 1}/{max_retries} after {wait_time}s")
                time.sleep(wait_time)
        
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                print(f"[Batch {batch_id}] Rate limit hit: {e}")
                return None  # Signal to switch model
            
            if attempt < max_retries - 1:
                wait_time = RETRY_DELAY * (attempt + 1)
                print(f"[Batch {batch_id}] Error: {e}. Retry after {wait_time}s")
                time.sleep(wait_time)
            else:
                print(f"[Batch {batch_id}] Failed after {max_retries} attempts")
                return []
    
    return []

def worker_task(args):
    model_name, prompt, batch_id = args
    return generate_with_retry(model_name, prompt, batch_id)

def main():
    prompt_config = load_prompt_config()
    original_data = load_jsonl_dataset(ORIGINAL_DATA_PATH)
    print(f"   Loaded {len(original_data)} original samples")
    
    existing_synthetic = load_jsonl_dataset(SYNTHETIC_DATA_PATH)
    print(f"   Found {len(existing_synthetic)} existing synthetic samples")
    
    progress = load_progress()
    total_generated = len(existing_synthetic)
    progress['total_generated'] = total_generated
    
    if total_generated >= TARGET_SAMPLES:
        print(f"Target already reached: {total_generated}/{TARGET_SAMPLES} samples")
        return
    
    remaining = TARGET_SAMPLES - total_generated
    print(f"\n2. Target: {TARGET_SAMPLES} samples")
    print(f"   Remaining: {remaining} samples")
    print(f"   Generating in batches of {SAMPLES_PER_REQUEST}")
    
    num_batches = (remaining + SAMPLES_PER_REQUEST - 1) // SAMPLES_PER_REQUEST
    print(f"   Total batches needed: {num_batches}")
    
    print(f"\n3. Starting generation with {NUM_WORKERS} parallel workers...")
    print(f"   Models available: {[m['name'] for m in MODELS]}")
    
    current_model_idx = progress.get('last_model_index', 0)
    batch_counter = 0
    
    while total_generated < TARGET_SAMPLES:
        current_model = MODELS[current_model_idx]
        model_name = current_model['name']
        
        samples_needed = min(TARGET_SAMPLES - total_generated, 
                           SAMPLES_PER_REQUEST * NUM_WORKERS)
        batches_this_round = (samples_needed + SAMPLES_PER_REQUEST - 1) // SAMPLES_PER_REQUEST
        
        print(f"Round using {model_name} ---")
        print(f"Samples needed: {samples_needed}")
        print(f"Batches: {batches_this_round}")

        tasks = []
        for i in range(batches_this_round):
            # Select random number of examples (2-5) for few-shot
            examples = select_random_examples(original_data, min_n=2, max_n=5)            
            prompt = create_prompt(prompt_config, examples, SAMPLES_PER_REQUEST)
            
            batch_id = batch_counter + i + 1
            tasks.append((model_name, prompt, batch_id))
        
        successful_batches = 0
        rate_limit_hit = False
        
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
            futures = {executor.submit(worker_task, task): task for task in tasks}
            
            for future in as_completed(futures):
                result = future.result()
                
                if result is None:  # Rate limit signal
                    rate_limit_hit = True
                    print(f"\n⚠ Rate limit detected for {model_name}")
                    break
                
                if result:
                    save_to_jsonl(result, SYNTHETIC_DATA_PATH, mode='a')
                    total_generated += len(result)
                    successful_batches += 1
                    
                    progress['total_generated'] = total_generated
                    progress['model_usage'][model_name] = progress['model_usage'].get(model_name, 0) + len(result)
                    save_progress(progress)
                    
                    print(f"✓ Progress: {total_generated}/{TARGET_SAMPLES} samples ({total_generated/TARGET_SAMPLES*100:.1f}%)")
                    
                    if total_generated >= TARGET_SAMPLES:
                        break
        
        batch_counter += batches_this_round
        
        if rate_limit_hit:
            current_model_idx = (current_model_idx + 1) % len(MODELS)
            progress['last_model_index'] = current_model_idx
            save_progress(progress)
            print(f"\n→ Switching to next model: {MODELS[current_model_idx]['name']}")
            time.sleep(5)
        
        if total_generated >= TARGET_SAMPLES:
            break
        
        time.sleep(2)

    print(f"Total samples generated: {total_generated}/{TARGET_SAMPLES}")
    print(f"Synthetic data saved to: {SYNTHETIC_DATA_PATH}")
    for model_name, count in progress['model_usage'].items():
        if count > 0:
            print(f"  {model_name}: {count} samples")
    
    final_data = load_jsonl_dataset(SYNTHETIC_DATA_PATH)
    print(f"  Total samples in file: {len(final_data)}")
    
    from collections import Counter
    intent_dist = Counter(item['intent'] for item in final_data)
    print(f"\nIntent distribution:")
    for intent in sorted(INTENT_CLASSES):
        count = intent_dist.get(intent, 0)
        print(f"  {intent}: {count}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Progress has been saved. Run the script again to resume.")
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
