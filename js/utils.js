// additional helpers
async function loadJSON(path) {
  const response = await fetch(path);

  if (!response.ok) {
    throw new Error(`failed to fetch ${path}: ${response.status}`);
  }

  return response.json();
}

function formatTags(tags) {
  return (tags ?? []).map((tag) => `<span class="tag">#${tag}</span>`).join("");
}

// renderers
function renderHeader(el) {
  el.innerHTML = `
    <h1>Mukesh</h1>
    <nav class="links">
      <a href="/index.html">home</a>
      <a href="/blog">blog</a>
      <a href="/micro">μblog</a>
      <a href="/work.html">work</a>
      <a href="/projects.html">projects</a>
      <a href="/contact.html">contact</a>
      <a href="/feeds">feeds</a>
    </nav>
  `;
}

async function renderList(el) {
  const data = await loadJSON(el.dataset.json);
  const items = data
    .filter((item) => !item.draft)
    .sort((a, b) => new Date(b.date) - new Date(a.date));

  const ul = document.createElement("ul");
  ul.className = "list";
  ul.innerHTML = items
    .map((item) => {
      const date = item.date ? `<span class="date">${item.date}</span>` : "";
      const description = item.description
        ? `<span> - ${item.description}</span>`
        : "";
      const tags = (item.tags ?? [])
        .map((tag) => `<span class="tag">#${tag}</span>`)
        .join(" ");

      return `
        <li>
          ${date}
          <a href="${item.url}">${item.title}</a>
          ${tags}${description}
        </li>
      `;
    })
    .join("");

  el.appendChild(ul);
}

async function renderMicroList(el) {
  console.log(window.location.search);

  const data = await loadJSON(el.dataset.json);
  const items = data.sort(
    (a, b) =>
      new Date(b.date.replace(" @ ", " ")) -
      new Date(a.date.replace(" @ ", " ")),
  );

  const div = document.createElement("div");
  const parser = new DOMParser();

  for (const item of items) {
    if (!item.url) {
      throw new Error("missing microblog link");
    }

    const response = await fetch(item.url);
    const page = await response.text();
    const doc = parser.parseFromString(page, "text/html");

    const link = document.createElement("a");
    link.href = item.url;
    link.className = "microblog-link";

    const wrapper = document.createElement("div");
    wrapper.className = "microblog-card";
    wrapper.innerHTML = doc.body.innerHTML;

    const footer = document.createElement("p");
    const tags = (item.tags ?? [])
      .map((tag) => `<br/><span class="tag">#${tag}</span>`)
      .join("");

    footer.innerHTML = `<hr>Published on: ${item.date}${tags}`;

    wrapper.appendChild(footer);
    link.appendChild(wrapper);
    div.appendChild(link);
  }

  el.appendChild(div);
}

async function renderBadges(el) {
  const items = await loadJSON(el.dataset.json);

  const div = document.createElement("div");
  div.className = "badges";
  div.innerHTML = items
    .map((item) => {
      const img = `<img src="${item.src}" alt="${item.name} badge">`;
      return item.href ? `<a href="${item.href}">${img}</a>` : img;
    })
    .join("");

  el.appendChild(div);
}

const components = {
  header: renderHeader,
  badges: renderBadges,
  list: renderList,
  "micro-list": renderMicroList,
};

function renderComponents() {
  document.querySelectorAll("[data-component]").forEach((el) => {
    const render = components[el.dataset.component];

    if (!render) {
      throw new Error(`unknown component: ${el.dataset.component}`);
    }

    Promise.resolve(render(el)).catch((error) => {
      throw new Error(`could not render ${el.dataset.component}: ${error}`);
    });
  });
}

// header helpers
async function prependBlogHeader(slug) {
  const data = await loadJSON("../public/data/blogs.json");
  const item = data.find((entry) => entry.url.endsWith(slug));

  if (!item) {
    return;
  }

  const header = document.createElement("header");
  header.innerHTML = `
    <nav class="blog-nav">
      <a href="/blog">← Go back</a>
      <a href="/index.html">Home</a>
    </nav>
    <div class="blog-header">
      <h1>${item.title}</h1>
      <p class="blog-meta">${item.date}</p>
      ${formatTags(item.tags)}
    </div>
  `;

  document.body.prepend(header);
}

async function prependMicroHeader(slug) {
  const data = await loadJSON("../public/data/micros.json");
  const item = data.find((entry) => entry.url.endsWith(slug));

  if (!item) {
    return;
  }

  const header = document.createElement("header");
  header.innerHTML = `
    <nav class="blog-nav">
      <a href="/micro">← All μblogs</a>
    </nav>
    <div class="blog-header">
      <h1>${item.date}</h1>
      ${formatTags(item.tags)}
    </div>
  `;

  document.body.prepend(header);
}

// custom elements
class Sidenote extends HTMLElement {
  connectedCallback() {
    const message = this.getAttribute("message");

    if (!message) {
      throw new Error("missing `message` attribute");
    }

    this.innerHTML = `
      <label for="sn-${null}" class="sidenote-toggle sidenote-number"></label>
      <input type="checkbox" id="sn-${null}" class="sidenote-toggle">
      <span class="sidenote">${message}</span>
    `;
  }
}

// core
async function initializePage() {
  renderComponents();

  const pathname = window.location.pathname;
  const blogParts = pathname.split("/blog/");
  const microParts = pathname.split("/micro/");

  if (blogParts.length === 2 && blogParts[1] !== "") {
    await prependBlogHeader(blogParts[1]);
  }

  if (microParts.length === 2 && microParts[1] !== "") {
    await prependMicroHeader(microParts[1]);
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initializePage);
} else {
  initializePage();
}
