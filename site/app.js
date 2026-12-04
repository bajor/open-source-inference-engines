// Search, filters and sorting for the catalog table. The rows are rendered at
// build time; this script only hides and reorders them, so the page still works
// without JavaScript.

const table = document.getElementById("engines");
const body = table.tBodies[0];
const rows = Array.from(body.rows);
const searchText = new Map(rows.map((row) => [row, row.textContent.toLocaleLowerCase()]));
const controls = document.getElementById("controls");
const search = document.getElementById("search");
const category = document.getElementById("category");
const hideArchived = document.getElementById("hide-archived");
const summary = document.getElementById("summary");
const sortButtons = Array.from(table.querySelectorAll("thead button[data-sort]"));

// Row attribute and comparison for each sortable column.
const SORT_KEYS = {
  name: { attribute: "data-name", numeric: false },
  category: { attribute: "data-category-order", numeric: true },
  stars: { attribute: "data-stars", numeric: true },
  updated: { attribute: "data-updated", numeric: false },
};
// Columns whose first click sorts the largest or newest values first.
const DESCENDING_FIRST = new Set(["stars", "updated"]);
let sortState = { key: "category", descending: false };

function isVisible(row, words) {
  if (category.value && row.dataset.category !== category.value) return false;
  if (hideArchived.checked && row.dataset.status === "archived") return false;
  return words.every((word) => searchText.get(row).includes(word));
}

function applyFilters() {
  const words = search.value.trim().toLocaleLowerCase().split(/\s+/);
  let shown = 0;
  for (const row of rows) {
    row.hidden = !isVisible(row, words);
    shown += row.hidden ? 0 : 1;
  }
  summary.textContent = `Widoczne: ${shown} z ${rows.length} silników.`;
}

function valueOf(row, attribute) {
  return row.getAttribute(attribute) ?? "";
}

function compareValues(left, right, { attribute, numeric }) {
  const a = valueOf(left, attribute);
  const b = valueOf(right, attribute);
  return numeric ? Number(a) - Number(b) : a.localeCompare(b);
}

function sortRows() {
  const spec = SORT_KEYS[sortState.key];
  const direction = sortState.descending ? -1 : 1;
  const missingLast = (row) => (valueOf(row, spec.attribute) === "" ? 1 : 0);
  const sorted = [...rows].sort(
    (left, right) =>
      missingLast(left) - missingLast(right) ||
      direction * compareValues(left, right, spec) ||
      compareValues(left, right, SORT_KEYS.name),
  );
  body.append(...sorted);
  for (const button of sortButtons) {
    const order = sortState.descending ? "descending" : "ascending";
    const active = button.dataset.sort === sortState.key;
    button.closest("th").setAttribute("aria-sort", active ? order : "none");
  }
}

function onSortClick(event) {
  const key = event.currentTarget.dataset.sort;
  sortState =
    sortState.key === key
      ? { key, descending: !sortState.descending }
      : { key, descending: DESCENDING_FIRST.has(key) };
  sortRows();
}

for (const button of sortButtons) button.addEventListener("click", onSortClick);
for (const input of [search, category, hideArchived]) input.addEventListener("input", applyFilters);
// A ?q= parameter pre-fills the search, so a filtered view can be shared as a link.
search.value = new URLSearchParams(window.location.search).get("q") ?? "";
controls.hidden = false;
sortRows();
applyFilters();
