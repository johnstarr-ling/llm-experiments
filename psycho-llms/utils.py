import torch
import torch.nn.functional as F


def sentence_surprisal(text, model, tokenizer, device='cpu'):
    'Compute surprisal for only the *last* sentence in a text.'
    parts = text.strip().rsplit('. ', 1)
    if len(parts) == 2:
        context       = parts[0] + '.'
        last_sentence = parts[1]
    else:
        context       = ''
        last_sentence = parts[0]

    if not last_sentence.endswith('.'):
        last_sentence += '.'

    # Tokenize
    context_ids  = tokenizer.encode(context, add_special_tokens=False) if context else []
    last_ids     = tokenizer.encode(last_sentence, add_special_tokens=False)
    input_ids    = context_ids + last_ids
    input_tensor = torch.tensor([input_ids]).to(device)

    with torch.no_grad():
        outputs        = model(input_tensor, labels=input_tensor)
        log_likelihood = -outputs.loss.item() * len(last_ids)

        # Sentence-level surprisal = -log p(last sentence | context)
    return -log_likelihood


def word_surprisal(text, model, tokenizer, device='cpu'):
    'Compute per-word surprisal for the *last* sentence in a text.'
    # rsplit preserves the period on the context half; split('. ') would strip it,
    #   which breaks the token boundary and collapses all tokens into one word
    parts = text.strip().rsplit('. ', 1)
    if len(parts) == 2:
        context       = parts[0] + '.'
        last_sentence = parts[1]
    else:
        context       = ''
        last_sentence = parts[0]

    if not last_sentence.endswith('.'):
        last_sentence += '.'

    full_text   = (context + ' ' + last_sentence) if context else last_sentence
    context_len = len(tokenizer.encode(context, add_special_tokens=False)) if context else 0

    # Tokenize the full string with offset mapping to handle GPT-2's
    #   byte-level BPE correctly (leading spaces are absorbed into the token,
    #   so gap detection fails — we check whether the token starts with a space)
    encoding  = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = encoding['input_ids']
    offsets   = encoding['offset_mapping']

    # Truncate from the left if we exceed the model's context window;
    #   n_positions is reliable for GPT-2 where model_max_length is not
    max_len = getattr(model.config, 'n_positions', None) or model.config.max_position_embeddings
    if len(input_ids) > max_len:
        overflow    = len(input_ids) - max_len
        input_ids   = input_ids[overflow:]
        offsets     = offsets[overflow:]
        context_len = max(0, context_len - overflow)

    input_tensor = torch.tensor([input_ids]).to(device)

    with torch.no_grad():
        outputs   = model(input_tensor)
        logits    = outputs.logits[0]
        log_probs = F.log_softmax(logits, dim=-1)

    # Align tokens to words using character offsets.
    #   GPT-2's BPE absorbs leading spaces into the token (" The" is one token),
    #   so there is no gap between adjacent tokens — gap detection always fails.
    #   The correct signal is: does this token's span start with a space?
    #   If yes, it's a new word; if no, it's a subword continuation.
    results      = []
    current_word = None
    current_surp = 0.0

    for i in range(context_len, len(input_ids)):
        token_id             = input_ids[i]
        char_start, char_end = offsets[i]

        # -log p(token_i | token_0 ... token_{i-1})
        token_surp = -log_probs[i - 1, token_id].item()

        # Space-initial token = new word; no space = subword continuation
        is_new_word = (current_word is None) or (full_text[char_start] == ' ')

        if is_new_word:
            if current_word is not None:
                results.append({'word': current_word, 'surprisal': current_surp})
            # Strip the leading space from the stored word string
            current_word = full_text[char_start:char_end].lstrip(' ')
            current_surp = token_surp
        else:
            current_word += full_text[char_start:char_end]
            current_surp += token_surp

    # Flush the last word
    if current_word is not None:
        results.append({'word': current_word, 'surprisal': current_surp})

    return results