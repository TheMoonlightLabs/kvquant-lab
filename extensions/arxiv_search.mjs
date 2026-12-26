/**
 * Pi Extension: arxiv_search
 * Adds a first-class `arxiv_search` tool to query the live arXiv Atom API
 * and return structured paper metadata (id, title, published, authors, abstract).
 */
export default function arxivSearchExtension(pi) {
  pi.registerTool({
    name: 'arxiv_search',
    label: 'arXiv Search',
    description: 'Search frontier arXiv papers via the live arXiv Atom API (returns id, title, published date, authors, and concise abstract).',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'arXiv search query (e.g. "cat:cs.LG AND all:speculative decoding")' },
        max_results: { type: 'integer', description: 'Max papers to return (1..10, default 5)' }
      },
      required: ['query']
    },
    async execute(_toolCallId, params) {
      const q = String(params.query || '').trim();
      const maxRes = Math.max(1, Math.min(10, Number(params.max_results) || 5));
      const url = `https://export.arxiv.org/api/query?search_query=${encodeURIComponent(q)}&sortBy=submittedDate&sortOrder=descending&max_results=${maxRes}`;
      const res = await fetch(url, { headers: { 'User-Agent': 'maya-pi-arxiv/1.0' } });
      if (!res.ok) {
        return { content: [{ type: 'text', text: `arXiv API error: HTTP ${res.status}` }], isError: true };
      }
      const xml = await res.text();
      const entries = [];
      const entryRegex = /<entry>([\s\S]*?)<\/entry>/g;
      let m;
      while ((m = entryRegex.exec(xml)) !== null) {
        const block = m[1];
        const getTag = (tag) => {
          const tm = new RegExp(`<${tag}[^>]*>([\\s\\S]*?)<\\/${tag}>`).exec(block);
          return tm ? tm[1].replace(/\s+/g, ' ').trim() : '';
        };
        const authors = [];
        const aRegex = /<name>([\s\S]*?)<\/name>/g;
        let am;
        while ((am = aRegex.exec(block)) !== null) authors.push(am[1].trim());
        entries.push({
          id: getTag('id'),
          title: getTag('title'),
          published: getTag('published'),
          authors: authors.slice(0, 5),
          summary: getTag('summary').slice(0, 320)
        });
      }
      return {
        content: [{ type: 'text', text: JSON.stringify({ query: q, count: entries.length, entries }, null, 2) }],
        details: { count: entries.length }
      };
    }
  });
}
