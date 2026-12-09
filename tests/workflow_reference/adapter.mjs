export async function buildContext(ordinary, getBrief, maxChars) {
  if (ordinary.length >= maxChars) return ordinary.slice(0, maxChars);
  let brief;
  try { brief = await getBrief(); } catch { return ordinary; }
  if (typeof brief !== 'string' || !brief.trim()) return ordinary;
  return (ordinary + (ordinary ? '\n\n' : '') + brief).slice(0, maxChars);
}
