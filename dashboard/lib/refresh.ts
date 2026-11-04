// How often the web pages and the desktop app ask while the pool's stream says
// what changed (U23). One place, with no dependencies, so the desktop imports
// it rather than declaring its own: the two drifted once already.

/** How often a query is asked while the stream says what changed. */
export const SLOW_MS = 30_000;

/** One revalidation per query a second at most: a re-plan publishes an event
 *  per stage, and progress arrives from every stage of every group. */
export const THROTTLE_MS = 1_000;
