/* Tiny in-memory cache for the last response of each resource key.
   Lets a view show data instantly when the user switches back to a stock. */
const store = new Map()
const LIMIT = 60

export function getCached(key) {
  return store.get(key)
}

export function setCached(key, value) {
  if (store.has(key)) store.delete(key)
  store.set(key, value)
  if (store.size > LIMIT) store.delete(store.keys().next().value)
}
