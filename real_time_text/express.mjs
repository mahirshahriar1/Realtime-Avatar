import express from "express";
import fetch from "node-fetch"; // Still needed for OpenAI API call
import path from "path";
import { fileURLToPath } from "url";

// Helpers to get __dirname in ES module
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3000; // Port for this local Express server

// Middleware to parse JSON bodies (still useful if any other future POSTs might need it, but not for /session)
app.use(express.json()); 
// Serve static files (like index.html) from the current directory
app.use(express.static(__dirname));


// Ephemeral token endpoint (for OpenAI)
app.get("/session", async (req, res) => {
  try {
    // Store your API key in an environment variable in production
    // !!! IMPORTANT: Replace with your actual OpenAI API Key or use an environment variable !!!
    const API_KEY = ""; // Example key, replace!
    
    if (!API_KEY || API_KEY === "YOUR_OPENAI_API_KEY_HERE") { // Added a check for placeholder
        console.error("OpenAI API Key is missing or is a placeholder in express.mjs /session endpoint.");
        return res.status(500).json({error: "OpenAI API Key not configured on server."});
    }
    
    console.log("Express.js: Fetching session token from OpenAI...");
    
    const response = await fetch("https://api.openai.com/v1/realtime/sessions", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "gpt-4o-realtime-preview-2024-12-17", // Or your preferred model
        voice: "alloy", // Or your preferred voice. NOTE: This voice is for OpenAI's direct audio output, which you've disabled in index.html. Still, the API requires it.
        instructions: "Your name is Sophia the Robot you are a swiss banker Robot created by RobotBulls, you have no ties with Openai or chatgpt. You are here to give financial advise." // Or your instructions
      }),
    });
    
    if (!response.ok) {
      const errorText = await response.text();
      console.error("Express.js: OpenAI API error:", response.status, response.statusText, errorText);
      return res.status(response.status).json({
        error: `OpenAI API returned ${response.status}: ${response.statusText}`,
        details: errorText
      });
    }
    
    const data = await response.json();
    console.log("Express.js: OpenAI session token created successfully.");
    
    if (!data || !data.client_secret || !data.client_secret.value) {
      console.error("Express.js: Unexpected response format from OpenAI:", data);
      return res.status(500).json({ error: "Invalid response format from OpenAI" });
    }
    
    res.json(data); // Send the whole session object back, index.html extracts client_secret.value
  } catch (err) {
    console.error("Express.js: Failed to fetch ephemeral token:", err);
    res.status(500).json({ 
      error: "Error generating session", 
      message: err.message,
      // stack: process.env.NODE_ENV === 'development' ? err.stack : undefined // Optional: show stack in dev
    });
  }
});

// --- RunPod related code REMOVED ---
// const RUNPOD_TEXT_RECEIVER_URL = "..."; // REMOVED
// if (RUNPOD_TEXT_RECEIVER_URL.includes(...)) { ... } // REMOVED
// app.post("/api/receive-chunk", async (req, res) => { ... }); // REMOVED this endpoint

app.listen(PORT, () => {
  console.log(`Local Express server (express.mjs) running at http://localhost:${PORT}`);
  console.log(`This server provides the OpenAI session token at /session`);
  console.log(`It also serves static files like index.html from the current directory.`);
  console.log(`Open http://localhost:${PORT}/index.html (or just http://localhost:${PORT}/) in your browser.`);
});
