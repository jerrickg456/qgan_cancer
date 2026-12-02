/**
 * Tiny, safe Markdown renderer for LLM explanations: paragraphs, **bold**,
 * *italic*, `code`, headings and "-"/"*"/"1." lists. No HTML is ever injected.
 */
function inline(text, keyPrefix) {
  const parts = [];
  const pattern = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g;
  let last = 0;
  let match;
  let i = 0;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    const token = match[0];
    const key = `${keyPrefix}-${i++}`;
    if (token.startsWith('**')) parts.push(<strong key={key} className="font-semibold text-strong">{token.slice(2, -2)}</strong>);
    else if (token.startsWith('`')) parts.push(<code key={key} className="mono rounded bg-white/5 px-1">{token.slice(1, -1)}</code>);
    else parts.push(<em key={key}>{token.slice(1, -1)}</em>);
    last = match.index + token.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

export default function MiniMarkdown({ text, className = '' }) {
  const blocks = [];
  let list = null;
  const flush = () => { if (list) { blocks.push(list); list = null; } };
  String(text || '').split(/\r?\n/).forEach((raw, index) => {
    const line = raw.trim();
    if (!line) { flush(); return; }
    const bullet = line.match(/^([-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      const ordered = /\d/.test(bullet[1]);
      if (!list || list.ordered !== ordered) { flush(); list = { type: 'list', ordered, items: [] }; }
      list.items.push(bullet[2]);
      return;
    }
    flush();
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (heading) blocks.push({ type: 'h', text: heading[1], index });
    else blocks.push({ type: 'p', text: line, index });
  });
  flush();
  return (
    <div className={`space-y-2.5 ${className}`}>
      {blocks.map((block, b) => {
        if (block.type === 'list') {
          const Tag = block.ordered ? 'ol' : 'ul';
          return (
            <Tag key={b} className={`${block.ordered ? 'list-decimal' : 'list-disc'} space-y-1 pl-5`}>
              {block.items.map((item, i) => <li key={i}>{inline(item, `${b}-${i}`)}</li>)}
            </Tag>
          );
        }
        if (block.type === 'h') return <p key={b} className="font-semibold text-strong">{inline(block.text, `${b}`)}</p>;
        return <p key={b}>{inline(block.text, `${b}`)}</p>;
      })}
    </div>
  );
}
