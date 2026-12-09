export async function buildContext(ordinary, getBrief, maxChars) {
  const brief = await getBrief();
  return (brief || ordinary).slice(0, maxChars);
}
