"""Prepare a private, provenance-bound N64 dialogue-editing performance workload.

The public selection contains only offsets, hashes and annotations. Source text,
prompts and tokenizer IDs are written to a new local output directory, never Git.
This is data preparation; it does not run inference or score response quality.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import statistics
import unicodedata
import urllib.request

SOURCE_URL = 'https://giocatorinintendo.wordpress.com/text-dump/oot-eng-usa/'
TONES = {
    'angry': "Saria is angry with Link because he has repeatedly dismissed her concerns.",
    'sad': "Saria feels hurt and disappointed by Link's recent behavior.",
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()


class ScriptCells(HTMLParser):
    """Extract td message boundaries inside the article, excluding site chrome."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.parts = None
        self.cells = []

    def handle_starttag(self, tag, attrs):
        if tag == 'div':
            if self.depth:
                self.depth += 1
            elif 'entry-content' in dict(attrs).get('class', '').split():
                self.depth = 1
        if self.depth and tag == 'td':
            if self.parts is not None:
                raise ValueError('Nested message cells are unsupported')
            self.parts = []
        if self.depth and tag == 'br' and self.parts is not None:
            self.parts.append('\n')

    def handle_data(self, data):
        if self.depth and self.parts is not None:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if self.depth and tag == 'td' and self.parts is not None:
            text = ''.join(self.parts).strip()
            if text:
                self.cells.append(text)
            self.parts = None
        if self.depth and tag == 'div':
            self.depth -= 1


def parse_script(data):
    page = data.decode('utf-8-sig', errors='strict')
    if 'Ocarina of Time' not in page or 'NTSC ENG' not in page:
        raise ValueError('Source is not the documented U.S. English script page')
    parser = ScriptCells()
    parser.feed(page)
    parser.close()
    if parser.parts is not None:
        raise ValueError('Unterminated source message')
    if not parser.cells or any('\ufffd' in text for text in parser.cells):
        raise ValueError('Empty/corrupt script')
    return parser.cells


def select_dialogues(cells, selection):
    if len(cells) != selection['source_message_count']:
        raise ValueError('Source message count changed; review a new selection')
    dialogues = []
    seen_ids, seen_cells = set(), set()
    for row in selection['dialogues']:
        index = row['source_cell_index']
        if type(index) is not int or not 0 <= index < len(cells):
            raise ValueError('Invalid source offset')
        if row['id'] in seen_ids or index in seen_cells:
            raise ValueError('Duplicate dialogue or source offset')
        seen_ids.add(row['id'])
        seen_cells.add(index)
        text = normalize(cells[index])
        if digest(text.encode('utf-8')) != row['source_text_sha256']:
            raise ValueError('Selected source text changed: ' + row['id'])
        choices = row.get('choice_labels', [])
        if choices:
            suffix = ' ' + ' '.join(choices)
            if not text.endswith(suffix):
                raise ValueError('Choice labels do not match source suffix')
            dialogue = text[:-len(suffix)].rstrip()
        else:
            dialogue = text
        dialogues.append(dict(row, raw_source_text=cells[index],
                              original_dialogue=dialogue, source_text=text))
    if not dialogues:
        raise ValueError('Empty selection')
    return dialogues


def edit_prompt(dialogue, tone):
    if tone not in TONES:
        raise ValueError('Unsupported emotional state')
    choices = dialogue.get('choice_labels', [])
    choice_rule = (' Player choice labels are fixed UI metadata and must not be '
                   'included or rewritten in your answer.' if choices else '')
    return (
        "Edit the following NPC dialogue from Saria to Link in The Legend of Zelda: "
        "Ocarina of Time. Keep Saria speaking in first person to Link.\n"
        f"Synthetic player-state update: {TONES[tone]}\n"
        f"Target emotional tone: {tone}.\n"
        "Preserve the original message's information, names and gameplay instructions. "
        "Change wording and emotional delivery; keep roughly the original length. "
        "Return only the complete edited dialogue, without quotes, labels or commentary."
        + choice_rule + '\nOriginal dialogue:\n' + dialogue['original_dialogue']
    )


def workload(dialogues):
    cases = []
    for dialogue in dialogues:
        for tone in TONES:
            prompt = edit_prompt(dialogue, tone)
            cases.append(dict(id=dialogue['id'] + '-' + tone,
                              source_dialogue_id=dialogue['id'], target_tone=tone,
                              synthetic_player_state=TONES[tone], prompt=prompt,
                              prompt_sha256=digest(prompt.encode('utf-8')),
                              original_dialogue=dialogue['original_dialogue'],
                              fixed_choice_labels=dialogue.get('choice_labels', []),
                              expected_output=None, semantic_quality_scored=False))
    return dict(schema_version=1, contract='npc-dialogue-edit-performance-v1',
                character='Saria', addressee='Link', cases=cases,
                split='development-performance-only', heldout=False,
                deadlines_assigned=False, arrival_rate_assigned=False,
                semantic_quality_scored=False,
                scope='Rewrite inputs for a future editor. No inference, true masked-edit API, '
                      'deadline finalization, accuracy labels or scheduling result is implied.')


def describe(values):
    return dict(n=len(values), min=min(values), mean=statistics.mean(values),
                sd=statistics.stdev(values) if len(values) > 1 else 0, max=max(values))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8', newline='\n')


def prepare(args):
    if args.output_dir.exists():
        raise ValueError('Preserve existing dataset; choose a new output directory')
    selection = json.loads(args.selection.read_text(encoding='utf-8-sig'))
    if selection['source_url'] != SOURCE_URL:
        raise ValueError('Unsupported selection source')
    args.output_dir.mkdir(parents=True)
    status = dict(success=None, phase='source')
    write_json(args.output_dir / 'status.json', status)
    try:
        if args.source_html:
            data = args.source_html.read_bytes()
            transport = 'existing-local-snapshot'
        else:
            request = urllib.request.Request(SOURCE_URL, headers={'User-Agent': 'LEGO-dialogue-research/1.0'})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read(4 * 1024 * 1024 + 1)
            transport = 'https-download'
        if len(data) > 4 * 1024 * 1024:
            raise ValueError('Unexpected source size')
        (args.output_dir / 'source.html').write_bytes(data)
        cells = parse_script(data)
        dialogues = select_dialogues(cells, selection)
        requests = workload(dialogues)
        records = [dict(source_cell_index=i, raw_source_text=t,
                        normalized_text=normalize(t)) for i, t in enumerate(cells)]
        write_json(args.output_dir / 'script-messages.json', records)
        (args.output_dir / 'script.txt').write_text('\n\n'.join(
            f'[source-cell:{i:04d}]\n{t}' for i, t in enumerate(cells)) + '\n',
            encoding='utf-8', newline='\n')
        write_json(args.output_dir / 'saria-dialogues.json', dialogues)
        write_json(args.output_dir / 'editing-workload.json', requests)
        summary = dict(script_messages=len(cells), selected_dialogues=len(dialogues),
                       edit_requests=len(requests['cases']), target_tones=list(TONES),
                       source_dialogue_words=describe([len(d['original_dialogue'].split()) for d in dialogues]),
                       source_dialogue_characters=describe([len(d['original_dialogue']) for d in dialogues]),
                       tokenizer_measured=False, inference_executed=False,
                       semantic_quality_scored=False, paper_ready=False)
        tokenizer_binding = None
        if args.tokenizer_dir:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir),
                                                       trust_remote_code=True, local_files_only=True)
            token_rows = []
            for case in requests['cases']:
                messages = [{'role': 'system', 'content': 'You are a helpful AI assistant.'},
                            {'role': 'user', 'content': case['prompt']}]
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                original_ids = tokenizer.encode(case['original_dialogue'], add_special_tokens=False)
                token_rows.append(dict(case_id=case['id'], prompt_ids=ids,
                                       original_dialogue_ids=original_ids))
            write_json(args.output_dir / 'tokenizer-inputs.json', token_rows)
            by_dialogue = {case['source_dialogue_id']: row['original_dialogue_ids']
                           for case, row in zip(requests['cases'], token_rows)}
            lengths = [len(ids) for ids in by_dialogue.values()]
            summary.update(tokenizer_measured=True, prompt_tokens=describe([len(r['prompt_ids']) for r in token_rows]),
                           source_dialogue_tokens=describe(lengths),
                           dialogues_with_original_over_active_32_positions=sum(n > 32 for n in lengths),
                           cases_with_original_over_active_32_positions=sum(len(r['original_dialogue_ids']) > 32 for r in token_rows),
                           output_canvas_selected=False,
                           note='Original token lengths are input sizing, not measured edited output lengths.')
            tokenizer_binding = {p.name: digest(p.read_bytes()) for p in sorted(args.tokenizer_dir.iterdir())
                                 if p.is_file() and p.suffix in ('.py', '.json', '.txt', '.model')}
        write_json(args.output_dir / 'summary.json', summary)
        manifest = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                        source_url=SOURCE_URL, source_html_sha256=digest(data), transport=transport,
                        source_version_claim=selection['source_version_claim'],
                        rom_revision_independently_verified=False,
                        source_selection_sha256=digest(args.selection.read_bytes()),
                        builder_sha256=digest(Path(__file__).read_bytes()),
                        tokenizer_file_sha256=tokenizer_binding,
                        attribution=selection['attribution'], limitations=selection['limitations'],
                        private_source_text=True, redistribution_in_git=False,
                        files={p.name: digest(p.read_bytes()) for p in sorted(args.output_dir.iterdir())
                               if p.is_file() and p.name != 'status.json'})
        write_json(args.output_dir / 'manifest.json', manifest)
        status.update(success=True, phase='complete')
        print(json.dumps(summary))
    except BaseException as exc:
        status.update(success=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(args.output_dir / 'status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-html', type=Path)
    parser.add_argument('--selection', type=Path,
                        default=Path(__file__).parent / 'configs/saria_dialogue_selection.json')
    parser.add_argument('--tokenizer-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
