/** The face from the role's card, or a coin for actions that need no card. */
const FACES = ["duke", "assassin", "captain", "ambassador", "contessa"];

export function Crest({ role }: { role: number | null }) {
  return role === null ? <span className="crest coin" aria-hidden /> : <img className="crest" src={`/cards/${FACES[role]}-face.webp`} alt="" />;
}
