import { marked } from "marked";
import DOMPurify from "dompurify";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorker from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { pipeline, env } from "@huggingface/transformers";

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorker;

env.allowLocalModels = false;

// Connect to HTML elements

const pdfFile = document.getElementById("pdfFile");
const status = document.getElementById("status");
const pagesDisplay = document.getElementById("pages");
const chunksDisplay = document.getElementById("chunks");
const dimensionsDisplay = document.getElementById("dimensions");
const askBtn = document.getElementById("askBtn");

let chunks = [];
let embeddings = [];
let extractor = null;

// Load embedding model

async function loadModel() {
    if (!extractor) {
        status.textContent = "Downloading AI embedding model...";

        extractor = await pipeline(
            "feature-extraction",
            "Xenova/all-MiniLM-L6-v2",
            { dtype: "q8", device: "wasm" }
        );
    }

    return extractor;
}

// Generate an embedding

async function embed(text) {
    const model = await loadModel();

    const output = await model(text, {
        pooling: "mean",
        normalize: true
    });

    return Array.from(output.data);
}

// Process PDF

pdfFile.addEventListener("change", async () => {

    const file = pdfFile.files[0];

    chunks = [];
    embeddings = [];

    askBtn.disabled = true;

    pagesDisplay.textContent = "—";
    chunksDisplay.textContent = "—";
    dimensionsDisplay.textContent = "—";

    if (!file) return;

    pdfFile.disabled = true;

    status.textContent = "Reading your PDF...";

    try {
        const buffer = await file.arrayBuffer();

        const pdf = await pdfjsLib.getDocument({
            data: buffer
        }).promise;

        // Extract and chunk text

        for (let pageNumber = 1;
             pageNumber <= pdf.numPages;
             pageNumber++) {

            const page = await pdf.getPage(pageNumber);
            const content = await page.getTextContent();

            const text = content.items
                .map(item => item.str || "")
                .join(" ");

            for (let start = 0;
                 start < text.length;
                 start += 400) {

                const chunk = text.slice(start, start + 500);

                if (chunk.trim()) {
                    chunks.push({
                        text: chunk,
                        page: pageNumber
                    });
                }

                if (start + 500 >= text.length) {
                    break;
                }
            }
        }

        pagesDisplay.textContent = pdf.numPages;
        chunksDisplay.textContent = chunks.length;

        if (chunks.length === 0) {
            status.textContent = "No readable text found.";
            return;
        }

        // Load the embedding model

        await loadModel();

        // Generate embeddings for every chunk

        for (let i = 0; i < chunks.length; i++) {

            status.textContent =
                `Generating embeddings: ${i + 1}/${chunks.length}`;

            const vector = await embed(chunks[i].text);

            embeddings.push(vector);
        }

        dimensionsDisplay.textContent = embeddings[0].length;

        status.textContent =
            "PDF processed and embeddings generated successfully!";

        console.log("Total chunks:", chunks.length);
        console.log("Embedding dimensions:", embeddings[0].length);

    } catch (error) {

        console.error(error);

        status.textContent =
            "Processing failed: " + error.message;

    } finally {

        pdfFile.disabled = false;

    }
});

// Semantic similarity for normalized vectors

function cosineSimilarity(a, b) {
    let score = 0;

    for (let i = 0; i < a.length; i++) {
        score += a[i] * b[i];
    }

    return score;
}

// Retrieve the top 3 relevant chunks

async function retrieve(question) {

    const questionEmbedding = await embed(question);

    const results = chunks.map((chunk, i) => ({
        text: chunk.text,
        page: chunk.page,
        score: cosineSimilarity(
            questionEmbedding,
            embeddings[i]
        )
    }));

    results.sort((a, b) => b.score - a.score);

    return results.slice(0, 3);
}

// Connect question and source elements

const questionInput = document.getElementById("question");
const sourcesSection = document.getElementById("sourcesSection");
const sourcesDisplay = document.getElementById("sources");

// Enable the button when embeddings are ready

function updateButton() {
    askBtn.disabled =
        chunks.length === 0 ||
        embeddings.length !== chunks.length ||
        pdfFile.disabled ||
        !questionInput.value.trim();
}

questionInput.addEventListener("input", updateButton);

const observer = new MutationObserver(updateButton);

observer.observe(pdfFile, {
    attributes: true,
    attributeFilter: ["disabled"]
});

pdfFile.addEventListener("change", () => {
    sourcesSection.hidden = true;
    sourcesDisplay.replaceChildren();
});

// Retrieve sources when the button is clicked

askBtn.addEventListener("click", async () => {

    const question = questionInput.value.trim();

    if (!question) return;

    askBtn.disabled = true;
    pdfFile.disabled = true;
    questionInput.disabled = true;

    status.textContent = "Searching your document...";

    try {

        const results = await retrieve(question);

        sourcesDisplay.replaceChildren();

        results.forEach((result, i) => {

            const source = document.createElement("div");

            const heading = document.createElement("h3");

            heading.textContent =
                `Source ${i + 1} — Page ${result.page}`;

            const score = document.createElement("p");

            score.textContent =
                `Similarity: ${result.score.toFixed(4)}`;

            const content = document.createElement("p");

            content.textContent = result.text;

            source.append(heading, score, content);

            sourcesDisplay.appendChild(source);
        });

        sourcesSection.hidden = false;
        sourcesSection.open = true;

        await generateAnswer(question, results);

    } catch (error) {

        console.error(error);

        status.textContent = "Retrieval failed.";

    } finally {

        pdfFile.disabled = false;
        questionInput.disabled = false;
        updateButton();

    }
});

// Connect answer elements

const answerSection = document.getElementById("answerSection");
const answerDisplay = document.getElementById("answer");

// Generate an answer using the backend

async function generateAnswer(question, results) {

    const context = results.map(result =>
        `[Page ${result.page}]\n${result.text}`
    ).join("\n\n");

    answerSection.hidden = false;
    answerDisplay.textContent = "Generating answer...";

    try {

        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question,
                context,
                password: document.getElementById("accessPassword").value
            })
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));

            answerDisplay.textContent =
                errorData.error || "Request failed. Please try again.";

            status.textContent = "Request unsuccessful.";
            return;
        }

        const data = await response.json();

        answerDisplay.innerHTML = DOMPurify.sanitize(
            marked.parse(data.answer || "No answer received."),
            { USE_PROFILES: { html: true },
              FORBID_TAGS: ["img", "style", "iframe"] }
        );

        status.textContent =
            "Answer generated successfully!";

    } catch (error) {

        console.error(error);

        answerDisplay.textContent =
            "Could not generate an answer.";

        status.textContent = "Answer generation failed.";

    }
}

// Clear previous answer when a new PDF is uploaded

pdfFile.addEventListener("change", () => {
    answerSection.hidden = true;
    answerDisplay.textContent = "";
});
