"""LLM interaction utilities - harness-integration branch.
call_llm is replaced by disk-based subagent dispatch.
See main.py --mode prep/post-extract/finalize."""
import json
import re


def call_llm(*args, **kwargs):
    raise RuntimeError(
        "call_llm() is disabled in harness-integration. "
        "Use '--mode prep' to prepare chunks, then dispatch subagents, "
        "then '--mode post-extract' and '--mode finalize'."
    )


def extract_json_from_text(text):
    """
    Extract JSON array from text that might contain additional content.

    Args:
        text: Text that may contain JSON

    Returns:
        The parsed JSON if found, None otherwise
    """
    # First, check if the text is wrapped in code blocks with triple backticks
    code_block_pattern = r'```(?:json)?\s*([\s\S]*?)```'
    code_match = re.search(code_block_pattern, text)
    if code_match:
        text = code_match.group(1).strip()
        print("Found JSON in code block, extracting content...")

    try:
        # Try direct parsing in case the response is already clean JSON
        return json.loads(text)
    except json.JSONDecodeError:
        # Look for opening and closing brackets of a JSON array
        start_idx = text.find('[')
        if start_idx == -1:
            print("No JSON array start found in text")
            return None

        # Simple bracket counting to find matching closing bracket
        bracket_count = 0
        complete_json = False
        for i in range(start_idx, len(text)):
            if text[i] == '[':
                bracket_count += 1
            elif text[i] == ']':
                bracket_count -= 1
                if bracket_count == 0:
                    json_str = text[start_idx:i+1]
                    complete_json = True
                    break

        # Handle complete JSON array
        if complete_json:
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                print("Found JSON-like structure but couldn't parse it.")
                print("Trying to fix common formatting issues...")

                fixed_json = re.sub(r'(\s*)(\w+)(\s*):(\s*)', r'\1"\2"\3:\4', json_str)
                fixed_json = re.sub(r',(\s*[\]}])', r'\1', fixed_json)

                try:
                    return json.loads(fixed_json)
                except Exception:
                    print("Could not fix JSON format issues")
        else:
            print("Found incomplete JSON array, attempting to complete it...")

            objects = []
            obj_start = -1
            brace_count = 0

            for i in range(start_idx + 1, len(text)):
                if text[i] == '{':
                    if brace_count == 0:
                        obj_start = i
                    brace_count += 1
                elif text[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        objects.append(text[obj_start:i+1])

            if objects:
                reconstructed_json = "[\n" + ",\n".join(objects) + "\n]"
                try:
                    return json.loads(reconstructed_json)
                except json.JSONDecodeError:
                    print("Couldn't parse reconstructed JSON array.")
                    print("Trying to fix common formatting issues...")

                    fixed_json = re.sub(r'(\s*)(\w+)(\s*):(\s*)', r'\1"\2"\3:\4', reconstructed_json)
                    fixed_json = re.sub(r',(\s*[\]}])', r'\1', fixed_json)

                    try:
                        return json.loads(fixed_json)
                    except Exception:
                        print("Could not fix JSON format issues in reconstructed array")

        print("No complete JSON array could be extracted")
        return None
