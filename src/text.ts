import { Tokenizer } from '@huggingface/tokenizers';

const BASE = 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main';

async function json(url: string): Promise<any> {
  const cache = 'caches' in self ? await caches.open('steerlm-tok-v1').catch(() => null) : null; // no Cache API on insecure origins
  let res = await cache?.match(url);
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(`tokenizer download failed (HTTP ${res.status})`);
    await cache?.put(url, res.clone()).catch(() => {});
  }
  return res.json();
}

export class Text {
  readonly eos: number;
  private bos: number;
  constructor(private tk: Tokenizer, cfg: { bos_token?: any; eos_token?: any }) {
    const name = (x: any) => (typeof x === 'string' ? x : x?.content);
    this.eos = tk.token_to_id(name(cfg.eos_token)) ?? 0;
    this.bos = tk.token_to_id(name(cfg.bos_token)) || this.eos;
  }
  encode(s: string): number[] {
    return this.tk.encode(s, { add_special_tokens: false }).ids;
  }
  piece(id: number): string {
    return this.tk.decode([id], { clean_up_tokenization_spaces: false });
  }
  /** Byte-level BPE can split one character over several tokens; decoding those alone yields U+FFFD.
   *  Feed ids in order: returns '' while a character is incomplete, then the whole character on its last token. */
  streamPiece(pend: number[], id: number): string {
    pend.push(id);
    const t = this.tk.decode(pend, { clean_up_tokenization_spaces: false });
    if (t.endsWith('�') && pend.length < 4) return '';
    pend.length = 0;
    return t;
  }
  /** Prompt ids; an empty prompt becomes a single BOS (or EOS) token. */
  prompt(s: string): number[] {
    const ids = this.encode(s);
    return ids.length ? ids : [this.bos];
  }
  /** Display text for each id of a whole sequence (see streamPiece). */
  pieces(ids: number[]): string[] {
    const pend: number[] = [];
    return ids.map((id) => this.streamPiece(pend, id));
  }
}

export async function loadText(): Promise<Text> {
  const [tj, tc] = await Promise.all([json(`${BASE}/tokenizer.json`), json(`${BASE}/tokenizer_config.json`)]);
  return new Text(new Tokenizer(tj, tc), tc);
}
