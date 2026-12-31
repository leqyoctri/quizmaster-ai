"use client";
import React, { useState, useEffect, useMemo, useRef, useCallback } from 'react';
import { initializeApp } from 'firebase/app';
import {
  getAuth,
  signInAnonymously,
  signInWithCustomToken,
  signInWithEmailAndPassword,
  signOut,
  onAuthStateChanged,
} from 'firebase/auth';
import {
  getFirestore,
  collection,
  addDoc,
  doc,
  getDoc,
  setDoc,
  updateDoc,
  deleteDoc,
  onSnapshot,
  serverTimestamp,
  query,
  limit,
} from 'firebase/firestore';
import {
  BookOpen,
  FileUp,
  PenTool,
  BarChart3,
  Sun,
  Moon,
  Search,
  X,
  Shuffle,
  Play,
  Eye,
  Share2,
  Edit3,
  Trash2,
  Sparkles,
  CheckCircle2,
  XCircle,
  Clock,
  ArrowUp,
  Trophy,
  Wifi,
  WifiOff,
  AlertCircle,
  Loader2,
  CheckSquare,
  Square,
  Layers,
  ChevronLeft,
  ChevronRight,
  RotateCcw,
  Save,
  Award,
  Copy,
  Check,
  Link2,
  ShieldCheck,
  User,
  LogOut,
  Lock,
  KeyRound,
} from 'lucide-react';

// ==========================================
// 1. CẤU HÌNH FIREBASE (ĐỌC TỪ VERCEL .ENV)
// ==========================================
const appId = process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID || 'quizmaster-ai-default';
let firebaseApp = null;
let auth = null;
let db = null;
let isFirebaseConfigured = false;

try {
  const firebaseConfig = {
    apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY,
    authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN,
    projectId: process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID,
    storageBucket: process.env.NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET,
    messagingSenderId: process.env.NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID,
    appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID,
  };

  if (firebaseConfig.apiKey && firebaseConfig.projectId) {
    firebaseApp = initializeApp(firebaseConfig);
    auth = getAuth(firebaseApp);
    db = getFirestore(firebaseApp);
    isFirebaseConfigured = true;
  }
} catch (err) {
  console.error('Lỗi khởi tạo Firebase:', err);
  isFirebaseConfigured = false;
}
// ==========================================
// 2. HÀM GỌI GEMINI API (CÓ EXPONENTIAL BACKOFF)
// ==========================================
const GEMINI_API_KEY = process.env.NEXT_PUBLIC_GEMINI_API_KEY || '';
const GEMINI_PROXY_URL = process.env.NEXT_PUBLIC_GEMINI_PROXY_URL || '/api/gemini';
const USE_GEMINI_PROXY =
  process.env.NEXT_PUBLIC_USE_GEMINI_PROXY === 'true' || !GEMINI_API_KEY;
const GEMINI_MODEL = process.env.NEXT_PUBLIC_GEMINI_MODEL || 'gemini-3-flash-preview';
let hasWarnedClientGeminiKey = false;

function safeParseGeminiJSON(result, fallbackMessage = 'Không nhận được dữ liệu JSON hợp lệ từ Gemini API.') {
  const candidate = result?.candidates?.[0];
  const finishReason = candidate?.finishReason;
  const rawText = candidate?.content?.parts?.[0]?.text;
  if (!rawText) {
    if (finishReason === 'MAX_TOKENS') {
      throw new Error('Phản hồi từ AI bị cắt do quá dài. Hãy giảm số lượng câu hỏi hoặc chia nhỏ tài liệu.');
    }
    throw new Error(fallbackMessage);
  }
  const cleaned = String(rawText)
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  try {
    return JSON.parse(cleaned);
  } catch (err) {
    if (finishReason === 'MAX_TOKENS') {
      throw new Error('Phản hồi JSON từ AI bị cắt giữa chừng. Hãy thử giảm số câu mỗi lượt.');
    }
    throw new Error('Dữ liệu JSON từ Gemini AI không hợp lệ. Vui lòng thử lại.');
  }
}

async function callGeminiWithBackoff(payload, retries = 3, timeoutMs = 90000) {
  if (!USE_GEMINI_PROXY && !hasWarnedClientGeminiKey && typeof window !== 'undefined') {
    hasWarnedClientGeminiKey = true;
    console.warn(
      '[QuizMaster Security] Đang gọi Gemini trực tiếp từ trình duyệt bằng NEXT_PUBLIC_GEMINI_API_KEY. Hãy chuyển sang route /api/gemini để ẩn API key.'
    );
  }

  const endpoint = USE_GEMINI_PROXY
    ? GEMINI_PROXY_URL
    : `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${GEMINI_API_KEY}`;
  const requestBody = USE_GEMINI_PROXY ? { model: GEMINI_MODEL, payload } : payload;

  let delay = 1000;
  for (let attempt = 0; attempt <= retries; attempt++) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestBody),
        signal: controller.signal,
      });
      if (!response.ok) {
        if ((response.status === 429 || response.status >= 500) && attempt < retries) {
          await new Promise((res) => setTimeout(res, delay));
          delay *= 2;
          continue;
        }
        throw new Error(
          USE_GEMINI_PROXY && response.status === 404
            ? 'Chưa cấu hình API proxy /api/gemini trên server.'
            : `HTTP ${response.status}`
        );
      }
      return await response.json();
    } catch (err) {
      if (attempt < retries) {
        await new Promise((res) => setTimeout(res, delay));
        delay *= 2;
        continue;
      }
      if (err?.name === 'AbortError') {
        throw new Error('Hết thời gian chờ phản hồi từ Gemini AI. Hãy thử giảm số câu hoặc dung lượng file.');
      }
      throw err;
    } finally {
      clearTimeout(timeoutId);
    }
  }
}

// Băm mật khẩu Khách bằng Web Crypto SHA-256 + salt ngẫu nhiên (không lưu plaintext mới)
function generateSalt(length = 16) {
  const bytes = new Uint8Array(length);
  if (typeof window !== 'undefined' && window.crypto?.getRandomValues) {
    window.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < length; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function hashPassword(password, salt) {
  const data = new TextEncoder().encode(`${salt}:${password}`);
  if (typeof window !== 'undefined' && window.crypto?.subtle) {
    const hashBuf = await window.crypto.subtle.digest('SHA-256', data);
    return Array.from(new Uint8Array(hashBuf), (b) => b.toString(16).padStart(2, '0')).join('');
  }
  throw new Error('Trình duyệt không hỗ trợ Web Crypto API để mã hóa mật khẩu.');
}

async function verifyGuestPassword(accountData, plainPassword) {
  if (!accountData) return { ok: false, isLegacy: false };
  if (accountData.passwordHash && accountData.passwordSalt) {
    const computed = await hashPassword(plainPassword, accountData.passwordSalt);
    return { ok: computed === accountData.passwordHash, isLegacy: false };
  }
  // Tương thích ngược với tài khoản cũ còn lưu trường password plaintext
  if (typeof accountData.password === 'string') {
    return { ok: accountData.password === plainPassword, isLegacy: true };
  }
  return { ok: false, isLegacy: false };
}

function getOwnerAllowlist() {
  const raw = process.env.NEXT_PUBLIC_OWNER_EMAILS || '';
  return raw
    .split(',')
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
}

function getEnvOwnerAccounts() {
  const accounts = [];
  if (process.env.NEXT_PUBLIC_OWNER_USERNAME && process.env.NEXT_PUBLIC_OWNER_PASSWORD) {
    accounts.push({
      username: process.env.NEXT_PUBLIC_OWNER_USERNAME,
      password: process.env.NEXT_PUBLIC_OWNER_PASSWORD,
      displayName: 'Chủ đề chính',
    });
  }
  if (process.env.NEXT_PUBLIC_OWNER2_USERNAME && process.env.NEXT_PUBLIC_OWNER2_PASSWORD) {
    accounts.push({
      username: process.env.NEXT_PUBLIC_OWNER2_USERNAME,
      password: process.env.NEXT_PUBLIC_OWNER2_PASSWORD,
      displayName: 'Chủ đề phụ',
    });
  }
  return accounts;
}

// Tạo câu hỏi trắc nghiệm có cấu trúc JSON bằng Gemini
async function generateQuestionsWithGemini({ topic, subject, count, difficultyNote, fillIfShort = false }) {
  const safeCount = Math.max(1, Math.min(100, Number(count) || 10));
  const fillRule = fillIfShort
    ? `Mục tiêu tối đa ${safeCount} câu. Nếu chủ đề hẹp hoặc ngắn, hãy tự bổ sung thêm câu hỏi trắc nghiệm sát chủ đề để đạt đủ ${safeCount} câu.`
    : `Tạo tối đa ${safeCount} câu hỏi có cơ sở rõ ràng. Không kéo dài lan man nếu chủ đề quá hẹp.`;

  const prompt = `Hãy tạo ${safeCount} câu hỏi trắc nghiệm bằng tiếng Việt về chủ đề: "${topic}" thuộc môn học: "${subject}".
${fillRule}
Yêu cầu phân bố mức độ: ${difficultyNote || '40% Nhận biết (nb), 40% Thông hiểu (th), 20% Vận dụng (vd)'}.
Mỗi câu hỏi có đúng 4 đáp án A, B, C, D (không ghi tiền tố A., B., C., D. trong nội dung đáp án).
correctIndex là số nguyên từ 0 đến 3.
level chỉ nhận một trong 3 giá trị: "nb", "th", "vd".
explanation giải thích ngắn gọn, dễ hiểu tại sao đáp án đó đúng.`;

  const payload = {
    contents: [{ parts: [{ text: prompt }] }],
    generationConfig: {
      responseMimeType: 'application/json',
      responseSchema: {
        type: 'ARRAY',
        items: {
          type: 'OBJECT',
          properties: {
            question: { type: 'STRING' },
            options: { type: 'ARRAY', items: { type: 'STRING' } },
            correctIndex: { type: 'INTEGER' },
            level: { type: 'STRING' },
            explanation: { type: 'STRING' },
          },
          propertyOrdering: ['question', 'options', 'correctIndex', 'level', 'explanation'],
        },
      },
    },
  };

  const result = await callGeminiWithBackoff(payload);
  const parsed = safeParseGeminiJSON(result, 'Không nhận được dữ liệu từ Gemini API');
  if (!Array.isArray(parsed)) throw new Error('Định dạng câu hỏi không hợp lệ');

  return parsed.slice(0, safeCount).map((q, idx) => ({
    id: `ai-${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
    question: String(q.question || '').trim(),
    options: Array.isArray(q.options) && q.options.length === 4 ? q.options.map(String) : ['Đáp án A', 'Đáp án B', 'Đáp án C', 'Đáp án D'],
    correctIndex: typeof q.correctIndex === 'number' && q.correctIndex >= 0 && q.correctIndex <= 3 ? q.correctIndex : 0,
    level: ['nb', 'th', 'vd'].includes(q.level) ? q.level : 'nb',
    explanation: String(q.explanation || 'Chưa có giải thích chi tiết.'),
    hasDetectedAnswer: true,
    detectedBy: fillIfShort ? 'ai-fill' : 'ai',
  }));
}
// Giải thích câu hỏi bằng Gemini API
async function explainQuestionWithGemini(q) {
  const letters = ['A', 'B', 'C', 'D'];
  const prompt = `Bạn là gia sư luyện thi xuất sắc. Hãy giải thích ngắn gọn (2-4 câu), rõ ràng, dễ hiểu bằng tiếng Việt cho câu hỏi trắc nghiệm sau:
Câu hỏi: ${q.question}
Các đáp án:
A. ${q.options?.[0] ?? ''}
B. ${q.options?.[1] ?? ''}
C. ${q.options?.[2] ?? ''}
D. ${q.options?.[3] ?? ''}
Đáp án đúng: ${letters[q.correctIndex] ?? 'A'}. ${q.options?.[q.correctIndex] ?? ''}`;

  const payload = {
    contents: [{ parts: [{ text: prompt }] }],
  };
  const result = await callGeminiWithBackoff(payload);
  const text = result?.candidates?.[0]?.content?.parts?.[0]?.text;
  return text ? text.trim() : 'Không thể tạo giải thích lúc này.';
}

// Dùng Gemini AI tự nhận diện đáp án đúng cho các câu chưa có dấu hiệu đáp án (tự chia chunk 20 câu/lượt)
async function detectMissingAnswersWithGemini(questions, chunkSize = 20) {
  const allResults = [];
  for (let start = 0; start < questions.length; start += chunkSize) {
    const slice = questions.slice(start, start + chunkSize);
    const payloadQuestions = slice.map((q, i) => ({
      index: start + i,
      question: q.question,
      options: q.options,
    }));

    const prompt = `Dưới đây là danh sách các câu hỏi trắc nghiệm chưa có đáp án. Hãy xác định đáp án đúng nhất cho từng câu hỏi.
Trả về JSON array, mỗi phần tử gồm:
- index: số thứ tự (giữ nguyên như đầu vào)
- correctIndex: số nguyên từ 0 đến 3 tương ứng A, B, C, D
- level: "nb" (Nhận biết), "th" (Thông hiểu) hoặc "vd" (Vận dụng)
- explanation: giải thích ngắn gọn bằng tiếng Việt.

Danh sách câu hỏi:
${JSON.stringify(payloadQuestions)}`;

    const payload = {
      contents: [{ parts: [{ text: prompt }] }],
      generationConfig: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: 'ARRAY',
          items: {
            type: 'OBJECT',
            properties: {
              index: { type: 'INTEGER' },
              correctIndex: { type: 'INTEGER' },
              level: { type: 'STRING' },
              explanation: { type: 'STRING' },
            },
            propertyOrdering: ['index', 'correctIndex', 'level', 'explanation'],
          },
        },
      },
    };

    const result = await callGeminiWithBackoff(payload);
    const parsed = safeParseGeminiJSON(result, 'Không nhận được phản hồi từ Gemini AI');
    if (Array.isArray(parsed)) {
      allResults.push(...parsed);
    }
  }
  return allResults;
}
// Tải thư viện ngoài động (mammoth cho .docx, pdf.js cho .pdf, jszip cho .pptx)
// Khuyến nghị dài hạn: cài trực tiếp qua npm (mammoth, pdfjs-dist, jszip) và dùng dynamic import().
const pendingExternalScripts = new Map();
function loadExternalScript(src, globalCheck) {
  if (typeof globalCheck === 'function' && globalCheck()) {
    return Promise.resolve();
  }
  if (pendingExternalScripts.has(src)) {
    return pendingExternalScripts.get(src);
  }
  const existing = document.querySelector(`script[src="${src}"]`);
  if (existing && existing.dataset.loaded === 'true') {
    return Promise.resolve();
  }
  if (existing) {
    existing.remove();
  }
  const promise = new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    script.async = true;
    script.crossOrigin = 'anonymous';
    script.onload = () => {
      script.dataset.loaded = 'true';
      pendingExternalScripts.delete(src);
      resolve();
    };
    script.onerror = () => {
      script.remove();
      pendingExternalScripts.delete(src);
      reject(new Error(`Không thể tải thư viện từ ${src}`));
    };
    document.head.appendChild(script);
  });
  pendingExternalScripts.set(src, promise);
  return promise;
}

// Trích xuất HTML/văn bản từ tệp Word (.docx), PDF (.pdf) hoặc TXT (.txt)
async function extractContentFromFile(file) {
  const name = file.name.toLowerCase();

  if (name.endsWith('.docx')) {
    await loadExternalScript('https://cdnjs.cloudflare.com/ajax/libs/mammoth/1.6.0/mammoth.browser.min.js', () => Boolean(window.mammoth));
    const arrayBuffer = await file.arrayBuffer();
    const result = await window.mammoth.convertToHtml(
      { arrayBuffer },
      {
        styleMap: [
          "u => mark",
          "highlight => mark",
        ],
      }
    );
    return { type: 'html', content: result.value || '' };
  }

  if (name.endsWith('.pdf')) {
    await loadExternalScript('https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js', () => Boolean(window.pdfjsLib));
    window.pdfjsLib.GlobalWorkerOptions.workerSrc =
      'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';
    const arrayBuffer = await file.arrayBuffer();
    const pdf = await window.pdfjsLib.getDocument({ data: arrayBuffer }).promise;
    let fullText = '';
    for (let i = 1; i <= pdf.numPages; i++) {
      const page = await pdf.getPage(i);
      const tc = await page.getTextContent();
      const pageLines = [];
      let lastY = null;
      let line = '';
      for (const item of tc.items) {
        const y = Math.round(item.transform?.[5] || 0);
        if (lastY !== null && Math.abs(y - lastY) > 4) {
          pageLines.push(line.trim());
          line = '';
        }
        line += (line ? ' ' : '') + item.str;
        lastY = y;
      }
      if (line.trim()) pageLines.push(line.trim());
      fullText += pageLines.join('\n') + '\n';
    }
    return { type: 'text', content: fullText };
  }

  const text = await file.text();
  return { type: 'text', content: text };
}
async function extractPptxSlidesText(file) {
  await loadExternalScript('https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js', () => Boolean(window.JSZip));
  const buffer = await file.arrayBuffer();
  const zip = await window.JSZip.loadAsync(buffer);
  const slideFiles = Object.keys(zip.files)
    .filter((name) => /^ppt\/slides\/slide\d+\.xml$/i.test(name))
    .sort((a, b) => {
      const na = Number((a.match(/slide(\d+)/i) || [])[1] || 0);
      const nb = Number((b.match(/slide(\d+)/i) || [])[1] || 0);
      return na - nb;
    });

  const parser = new DOMParser();
  const parts = [];
  for (let i = 0; i < slideFiles.length; i++) {
    const xml = await zip.files[slideFiles[i]].async('string');
    const doc = parser.parseFromString(xml, 'application/xml');
    const texts = Array.from(doc.getElementsByTagNameNS('*', 't'))
      .map((el) => (el.textContent || '').trim())
      .filter(Boolean);
    if (texts.length > 0) {
      parts.push(`--- Slide ${i + 1} ---\n${texts.join(' ')}`);
    }
  }
  return parts.join('\n\n');
}

async function generateQuestionsFromLecture({
  title,
  subject,
  count,
  scope,
  structureHint,
  file,
  extraText,
  fillWithAI = false,
}) {
  const targetCount = Math.max(1, Math.min(100, Number(count) || 10));
  const MAX_LECTURE_CHARS = 35000;
  let wasTruncated = false;
  const parts = [];

  const scopeNote =
    scope === 'strict'
      ? 'Chỉ bám sát kiến thức có trong bài giảng, không suy diễn ngoài tài liệu.'
      : 'Bám sát bài giảng và mở rộng thêm câu hỏi liên hệ/tình huống sát chủ đề.';

  const structureNote =
    structureHint === 'chapter'
      ? 'Ưu tiên gán unitType="chapter" và unitLabel dạng "Chương X: ...".'
      : structureHint === 'lesson'
        ? 'Ưu tiên gán unitType="lesson" và unitLabel dạng "Bài X: ...".'
        : 'Tự nhận diện cấu trúc tài liệu: dùng unitType="chapter" nếu theo Chương, "lesson" nếu theo Bài, hoặc "" nếu không rõ.';

  const fillNote = fillWithAI
    ? `Mục tiêu tối đa ${targetCount} câu. Nếu tài liệu ngắn hoặc thiếu ý, HÃY tự bổ sung thêm câu hỏi trắc nghiệm sát chủ đề môn học để đạt đủ ${targetCount} câu.`
    : `CHỈ trích xuất câu hỏi có cơ sở trực tiếp trong tài liệu, TỐI ĐA ${targetCount} câu. TUYỆT ĐỐI KHÔNG bịa thêm câu hỏi ngoài tài liệu nếu tài liệu ngắn — nếu chỉ đủ X câu (X < ${targetCount}) thì chỉ trả về X câu.`;

  parts.push({
    text: `Trích xuất kiến thức từ bài giảng "${title || 'Bài giảng'}" (môn: ${subject || 'Tổng hợp'}).
${fillNote}
${scopeNote}
${structureNote}
Mỗi câu có đúng 4 đáp án A, B, C, D (không ghi tiền tố A./B./C./D. trong options).
correctIndex là số nguyên 0..3.
explanation giải thích ngắn gọn theo nội dung slide/tài liệu.`,
  });

  if (extraText && extraText.trim()) {
    const trimmed = extraText.trim();
    if (trimmed.length > MAX_LECTURE_CHARS) wasTruncated = true;
    parts.push({ text: `Nội dung bổ sung:\n${trimmed.slice(0, MAX_LECTURE_CHARS)}` });
  }

  if (file) {
    const lower = file.name.toLowerCase();
    if (lower.endsWith('.pptx')) {
      const slideText = await extractPptxSlidesText(file);
      if (!slideText.trim()) {
        throw new Error('Không đọc được chữ trong .pptx. Hãy xuất sang PDF hoặc ảnh slide.');
      }
      if (slideText.length > MAX_LECTURE_CHARS) wasTruncated = true;
      parts.push({ text: `Nội dung trích xuất từ PowerPoint:\n${slideText.slice(0, MAX_LECTURE_CHARS)}` });
    } else if (lower.endsWith('.pdf') || /\.(png|jpe?g|webp)$/i.test(lower)) {
      const base64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || '').split(',')[1] || '');
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      parts.push({
        inlineData: {
          mimeType: file.type || (lower.endsWith('.pdf') ? 'application/pdf' : 'image/jpeg'),
          data: base64,
        },
      });
    } else {
      const extracted = await extractContentFromFile(file);
      const raw = extracted.type === 'html' ? extracted.content.replace(/<[^>]+>/g, ' ') : extracted.content;
      const rawStr = String(raw || '');
      if (rawStr.length > MAX_LECTURE_CHARS) wasTruncated = true;
      parts.push({ text: `Nội dung tài liệu:\n${rawStr.slice(0, MAX_LECTURE_CHARS)}` });
    }
  }

  const payload = {
    contents: [{ parts }],
    generationConfig: {
      responseMimeType: 'application/json',
      responseSchema: {
        type: 'ARRAY',
        items: {
          type: 'OBJECT',
          properties: {
            question: { type: 'STRING' },
            options: { type: 'ARRAY', items: { type: 'STRING' } },
            correctIndex: { type: 'INTEGER' },
            explanation: { type: 'STRING' },
            unitType: { type: 'STRING' },
            unitLabel: { type: 'STRING' },
          },
          propertyOrdering: ['question', 'options', 'correctIndex', 'explanation', 'unitType', 'unitLabel'],
        },
      },
    },
  };

  const result = await callGeminiWithBackoff(payload);
  const parsed = safeParseGeminiJSON(result, 'Gemini không trả về câu hỏi từ bài giảng.');
  if (!Array.isArray(parsed)) throw new Error('Định dạng dữ liệu không hợp lệ.');

  const capped = parsed.slice(0, targetCount);

  const questions = capped.map((q, idx) => {
    const unitLabel = String(q.unitLabel || '').trim() || null;
    const unitType =
      q.unitType === 'chapter' || q.unitType === 'lesson'
        ? q.unitType
        : structureHint === 'chapter' || structureHint === 'lesson'
          ? structureHint
          : null;

    return {
      id: `lec-${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
      question: String(q.question || '').trim(),
      options:
        Array.isArray(q.options) && q.options.length === 4
          ? q.options.map(String)
          : ['Đáp án A', 'Đáp án B', 'Đáp án C', 'Đáp án D'],
      correctIndex:
        typeof q.correctIndex === 'number' && q.correctIndex >= 0 && q.correctIndex <= 3
          ? q.correctIndex
          : 0,
      level: null,
      levelClassified: false,
      explanation: String(q.explanation || '').trim(),
      unitType,
      unitLabel,
      chapter: unitLabel,
      hasDetectedAnswer: true,
      detectedBy: fillWithAI ? 'ai-fill' : 'ai',
    };
  });

  return { questions, truncated: wasTruncated };
}

// Chia văn bản đề thi dài theo ranh giới câu hỏi để tránh chạm giới hạn token
function splitQuizTextIntoChunks(rawText, maxChunkChars = 14000) {
  const text = String(rawText || '').trim();
  if (text.length <= maxChunkChars) return [text];
  const blocks = text.split(/\n(?=(?:Câu|Question)\s*\d+[:.)]|\d+[:.)]\s+)/i);
  const chunks = [];
  let current = '';
  for (const block of blocks) {
    if (current && current.length + block.length + 1 > maxChunkChars) {
      chunks.push(current.trim());
      current = block;
    } else {
      current += (current ? '\n' : '') + block;
    }
  }
  if (current.trim()) chunks.push(current.trim());
  return chunks.length > 0 ? chunks : [text];
}

// Phân tích đề thi thông minh toàn diện bằng Gemini AI (tự tách câu, ghép bảng đáp án, phân loại mức độ)
async function parseAndAnalyzeQuizWithGemini(rawText) {
  const chunks = splitQuizTextIntoChunks(rawText, 14000);
  const collected = [];

  for (let cIdx = 0; cIdx < chunks.length; cIdx++) {
    const chunkText = chunks[cIdx];
    const prompt = `Bạn là chuyên gia số hóa đề thi trắc nghiệm. Hãy đọc toàn bộ văn bản đề thi dưới đây và trích xuất thành danh sách câu hỏi chuẩn JSON.

Yêu cầu bắt buộc:
1. Nhận diện mọi định dạng câu hỏi (Câu 1, 1., 1), có hoặc không có tiêu đề, đáp án nằm dọc hoặc nằm ngang cùng 1 dòng).
2. Tự nhận diện đáp án đúng từ: dấu *, in đậm, gạch chân, dòng "Đáp án: X", HOẶC bảng đáp án ở cuối văn bản. Nếu câu nào hoàn toàn không có đáp án sẵn, hãy dùng kiến thức chuyên môn để chọn đáp án đúng nhất.
3. Bỏ toàn bộ ký hiệu đầu đáp án (như A., B., *A., 1.) khỏi nội dung options.
4. Phân loại chính xác level: "nb" (Nhận biết), "th" (Thông hiểu), "vd" (Vận dụng).
5. Viết explanation ngắn gọn (2-3 câu): giải thích tại sao đúng, mẹo nhớ nhanh hoặc phân biệt với đáp án dễ nhầm.

Văn bản đề thi${chunks.length > 1 ? ` (Phần ${cIdx + 1}/${chunks.length})` : ''}:
${chunkText}`;

    const payload = {
      contents: [{ parts: [{ text: prompt }] }],
      generationConfig: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: 'ARRAY',
          items: {
            type: 'OBJECT',
            properties: {
              question: { type: 'STRING' },
              options: { type: 'ARRAY', items: { type: 'STRING' } },
              correctIndex: { type: 'INTEGER' },
              level: { type: 'STRING' },
              explanation: { type: 'STRING' },
              detectedBy: { type: 'STRING' },
            },
            propertyOrdering: ['question', 'options', 'correctIndex', 'level', 'explanation', 'detectedBy'],
          },
        },
      },
    };

    const result = await callGeminiWithBackoff(payload);
    const parsed = safeParseGeminiJSON(result, 'Gemini không trả về dữ liệu phân tích.');
    if (!Array.isArray(parsed)) throw new Error('Dữ liệu AI trả về không đúng định dạng mảng.');
    collected.push(...parsed);
  }

  return collected.map((q, idx) => {
    const validLevel = ['nb', 'th', 'vd'].includes(q.level) ? q.level : null;
    const opts = Array.isArray(q.options) && q.options.length >= 2 ? q.options.map(String) : ['A', 'B', 'C', 'D'];
    return {
      id: `smart-ai-${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
      question: String(q.question || '').trim(),
      options: opts,
      correctIndex:
        typeof q.correctIndex === 'number' && q.correctIndex >= 0 && q.correctIndex < opts.length
          ? q.correctIndex
          : 0,
      level: validLevel,
      levelClassified: Boolean(validLevel),
      explanation: String(q.explanation || '').trim(),
      hasDetectedAnswer: true,
      detectedBy: q.detectedBy || 'ai',
    };
  });
}



// Kiểm tra một chuỗi hoặc phần tử HTML có định dạng in đậm / in nghiêng / tô sáng / dấu *
function detectFormattedMarker(htmlLine, plainLine) {
  const trimmedPlain = plainLine.trim();
  // 1. Dấu * ở đầu hoặc cuối đáp án
  if (/\*$/.test(trimmedPlain) || /^\*/.test(trimmedPlain) || /^([A-D])\s*[\*]/i.test(trimmedPlain) || /^[\*]\s*([A-D])[:.)]/i.test(trimmedPlain)) {
    return 'asterisk';
  }
  // 2. Markdown **đậm** hoặc *nghiêng*
  if (/\*\*.+\*\*/.test(trimmedPlain)) return 'bold';
  if (htmlLine) {
    // 3. Tô sáng (mark / background)
    if (/<mark\b/i.test(htmlLine) || /background(-color)?\s*:/i.test(htmlLine)) return 'highlight';
    // 4. In đậm (strong / b / font-weight: bold)
    if (/<(strong|b)\b/i.test(htmlLine) || /font-weight\s*:\s*(bold|[6-9]00)/i.test(htmlLine)) return 'bold';
    // 5. In nghiêng (em / i / font-style: italic)
    if (/<(em|i)\b/i.test(htmlLine) || /font-style\s*:\s*italic/i.test(htmlLine)) return 'italic';
  }
  return null;
}

// ==========================================
// 3. DỮ LIỆU MẪU BAN ĐẦU
// ==========================================
const INITIAL_EXAMS = [
  {
    id: 'exam-toan-12',
    title: 'Đề ôn tập Giải tích & Đạo hàm',
    subject: 'Toán học',
    createdAt: Date.now() - 86400000 * 2,
    questions: [
      {
        id: 't1',
        question: 'Đạo hàm của hàm số y = x³ - 3x + 2 là gì?',
        options: ['y\' = 3x² - 3', 'y\' = 3x² + 3', 'y\' = x² - 3', 'y\' = 3x - 3'],
        correctIndex: 0,
        level: 'nb',
        explanation: 'Áp dụng công thức (xⁿ)\' = n·xⁿ⁻¹, ta được (x³)\' = 3x², (-3x)\' = -3, (2)\' = 0.',
      },
      {
        id: 't2',
        question: 'Hàm số y = x³ - 3x² + 1 có bao nhiêu điểm cực trị?',
        options: ['0', '1', '2', '3'],
        correctIndex: 2,
        level: 'th',
        explanation: 'y\' = 3x² - 6x = 0 ⇔ x = 0 hoặc x = 2. Hai nghiệm phân biệt nên có 2 điểm cực trị.',
      },
      {
        id: 't3',
        question: 'Tiệm cận ngang của đồ thị hàm số y = (2x - 1) / (x + 3) là đường thẳng:',
        options: ['x = -3', 'y = 2', 'y = -1/3', 'y = 1'],
        correctIndex: 1,
        level: 'nb',
        explanation: 'Giới hạn của y khi x → ±∞ là tỉ số hệ số bậc cao nhất của tử và mẫu: 2 / 1 = 2.',
      },
      {
        id: 't4',
        question: 'Giá trị lớn nhất của hàm số y = -x² + 4x - 1 trên đoạn [0; 3] là:',
        options: ['2', '3', '-1', '4'],
        correctIndex: 1,
        level: 'th',
        explanation: 'y\' = -2x + 4 = 0 ⇔ x = 2 ∈ [0; 3]. Ta có y(0) = -1, y(2) = 3, y(3) = 2. Vậy GTLN là 3.',
      },
      {
        id: 't5',
        question: 'Tìm m để hàm số y = (1/3)x³ - mx² + 4x - 1 đồng biến trên ℝ.',
        options: ['-2 ≤ m ≤ 2', 'm ≥ 2 hoặc m ≤ -2', '-4 ≤ m ≤ 4', 'm > 2'],
        correctIndex: 0,
        level: 'vd',
        explanation: 'y\' = x² - 2mx + 4 ≥ 0 ∀x ∈ ℝ ⇔ Δ\' = m² - 4 ≤ 0 ⇔ -2 ≤ m ≤ 2.',
      },
    ],
  },
  {
    id: 'exam-ly-12',
    title: 'Dao động cơ & Sóng cơ bản',
    subject: 'Vật lý',
    createdAt: Date.now() - 86400000,
    questions: [
      {
        id: 'l1',
        question: 'Chu kì dao động điều hòa của con lắc đơn có chiều dài l tại nơi có gia tốc g là:',
        options: ['T = 2π√(g/l)', 'T = 2π√(l/g)', 'T = (1/2π)√(l/g)', 'T = √(l/g)'],
        correctIndex: 1,
        level: 'nb',
        explanation: 'Công thức chuẩn xác cho chu kì con lắc đơn là T = 2π√(l/g).',
      },
      {
        id: 'l2',
        question: 'Trong dao động điều hòa, đại lượng nào luôn không đổi theo thời gian?',
        options: ['Vận tốc', 'Gia tốc', 'Cơ năng', 'Li độ'],
        correctIndex: 2,
        level: 'nb',
        explanation: 'Khi bỏ qua ma sát, cơ năng W = ½mω²A² được bảo toàn theo thời gian.',
      },
      {
        id: 'l3',
        question: 'Một sóng cơ có tần số 50 Hz lan truyền với tốc độ 20 m/s. Bước sóng λ bằng:',
        options: ['0,4 m', '2,5 m', '1000 m', '0,2 m'],
        correctIndex: 0,
        level: 'th',
        explanation: 'Áp dụng công thức λ = v / f = 20 / 50 = 0,4 m.',
      },
      {
        id: 'l4',
        question: 'Con lắc lò xo treo thẳng đứng có Δl = 4 cm tại vị trí cân bằng (g = π² = 10 m/s²). Chu kì dao động là:',
        options: ['0,2 s', '0,4 s', '0,8 s', '1,0 s'],
        correctIndex: 1,
        level: 'th',
        explanation: 'T = 2π√(Δl/g) = 2π√(0,04 / π²) = 2 × 0,2 = 0,4 s.',
      },
      {
        id: 'l5',
        question: 'Hai dao động cùng phương x₁ = 3cos(ωt) và x₂ = 4cos(ωt + π/2) có biên độ tổng hợp là:',
        options: ['7 cm', '1 cm', '5 cm', '12 cm'],
        correctIndex: 2,
        level: 'vd',
        explanation: 'Hai dao động vuông pha nhau nên A = √(A₁² + A₂²) = √(3² + 4²) = 5 cm.',
      },
    ],
  },
  {
    id: 'exam-eng-12',
    title: 'Ngữ pháp & Từ vựng Tiếng Anh THPT',
    subject: 'Tiếng Anh',
    createdAt: Date.now() - 3600000 * 6,
    questions: [
      {
        id: 'e1',
        question: 'She _____ in Hanoi for five years before moving to Da Nang.',
        options: ['lives', 'has lived', 'had lived', 'is living'],
        correctIndex: 2,
        level: 'th',
        explanation: 'Hành động xảy ra và hoàn thành trước một hành động khác trong quá khứ (before moving) → dùng quá khứ hoàn thành (had lived).',
      },
      {
        id: 'e2',
        question: 'If I _____ you, I would take that opportunity immediately.',
        options: ['am', 'was', 'were', 'had been'],
        correctIndex: 2,
        level: 'nb',
        explanation: 'Câu điều kiện loại 2 diễn tả giả thiết trái với hiện tại, dùng "were" cho mọi chủ ngữ.',
      },
      {
        id: 'e3',
        question: 'The book _____ by the famous author won several international awards.',
        options: ['writing', 'written', 'wrote', 'to write'],
        correctIndex: 1,
        level: 'th',
        explanation: 'Rút gọn mệnh đề quan hệ dạng bị động: "which was written" → "written".',
      },
      {
        id: 'e4',
        question: 'Choose the word CLOSEST in meaning to "rapidly":',
        options: ['slowly', 'quickly', 'quietly', 'carefully'],
        correctIndex: 1,
        level: 'nb',
        explanation: '"rapidly" nghĩa là một cách nhanh chóng, đồng nghĩa với "quickly".',
      },
      {
        id: 'e5',
        question: 'Not until the bell rang _____ that the exam was over.',
        options: ['the students realized', 'did the students realize', 'the students did realize', 'realized the students'],
        correctIndex: 1,
        level: 'vd',
        explanation: 'Cấu trúc đảo ngữ với "Not until + mệnh đề + trợ động từ + S + V nguyên mẫu".',
      },
    ],
  },
];

const INITIAL_LEADERBOARD = [
  { id: 'lb-1', name: 'Minh Anh', score: 9.5, correct: 19, total: 20, examTitle: 'Đề tổng hợp THPT', timeSeconds: 420, createdAt: Date.now() - 86400000 },
  { id: 'lb-2', name: 'Hoàng Nam', score: 9.0, correct: 9, total: 10, examTitle: 'Đề ôn tập Giải tích & Đạo hàm', timeSeconds: 290, createdAt: Date.now() - 43200000 },
  { id: 'lb-3', name: 'Thu Hà', score: 8.5, correct: 17, total: 20, examTitle: 'Dao động cơ & Sóng cơ bản', timeSeconds: 510, createdAt: Date.now() - 20000000 },
];

// ==========================================
// 4. HÀM TIỆN ÍCH
// ==========================================
function formatTimer(seconds) {
  const m = Math.floor(seconds / 60).toString().padStart(2, '0');
  const s = (seconds % 60).toString().padStart(2, '0');
  return `${m}:${s}`;
}

function shuffleArray(arr) {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function getLevelBadge(level) {
  if (level === 'nb') {
    return {
      label: 'Nhận biết',
      cls: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30',
    };
  }
  if (level === 'th') {
    return {
      label: 'Thông hiểu',
      cls: 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/30',
    };
  }
  if (level === 'vd') {
    return {
      label: 'Vận dụng',
      cls: 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/30',
    };
  }
  return {
    label: 'Chưa phân loại',
    cls: 'bg-slate-500/10 text-slate-600 dark:text-slate-400 border-slate-400/30',
  };
}

function computeQuizScore(quiz) {
  const questions = quiz?.questions || [];
  const answers = quiz?.answers || {};
  const correct = questions.reduce(
    (sum, q, idx) => (answers[idx] === q.correctIndex ? sum + 1 : sum),
    0
  );
  const total = questions.length;
  const score = total > 0 ? Number(((correct / total) * 10).toFixed(2)) : 0;
  return { correct, total, score };
}

function sortLeaderboard(rows = []) {
  return [...rows].sort((a, b) => {
    if ((b.score || 0) !== (a.score || 0)) return (b.score || 0) - (a.score || 0);
    if ((a.timeSeconds || 0) !== (b.timeSeconds || 0)) return (a.timeSeconds || 0) - (b.timeSeconds || 0);
    return (b.createdAt || 0) - (a.createdAt || 0);
  });
}

function examFingerprint(exam) {
  const firstQ = normalizeQuestionKey(exam?.questions?.[0]?.question || '');
  const lastQ = normalizeQuestionKey(exam?.questions?.[exam.questions.length - 1]?.question || '');
  return `${normalizeQuestionKey(exam?.title || '')}|${exam?.questions?.length || 0}|${firstQ.slice(0, 40)}|${lastQ.slice(0, 40)}`;
}

// Mã hóa / giải mã đề thi thành chuỗi di động tự chứa (ưu tiên nén gzip QM2:, tương thích ngược QM1:)
function bytesToBase64(bytes) {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function base64ToBytes(b64) {
  const binary = atob(b64.trim());
  return Uint8Array.from(binary, (c) => c.charCodeAt(0));
}

function buildDecodedExamObject(data) {
  if (!data || !Array.isArray(data.q)) return null;
  return {
    id: `portable-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    title: data.t || 'Đề thi được chia sẻ',
    subject: data.s || 'Tổng hợp',
    createdAt: Date.now(),
    questions: data.q.map((item, idx) => {
      const validLevel = ['nb', 'th', 'vd'].includes(item.l) ? item.l : null;
      return {
        id: `pq-${Date.now()}-${idx}`,
        question: item.q || '',
        options: Array.isArray(item.o) ? item.o : [],
        correctIndex: typeof item.c === 'number' ? item.c : 0,
        level: validLevel,
        levelClassified: Boolean(validLevel),
        explanation: item.e || '',
        unitLabel: item.u || null,
        chapter: item.u || null,
      };
    }),
  };
}

function encodeExamPayload(exam) {
  return JSON.stringify({
    t: exam.title,
    s: exam.subject || 'Tổng hợp',
    q: (exam.questions || []).map((item) => ({
      q: item.question,
      o: item.options,
      c: item.correctIndex,
      l: ['nb', 'th', 'vd'].includes(item.level) ? item.level : '',
      e: item.explanation || '',
      ...(item.unitLabel || item.chapter ? { u: item.unitLabel || item.chapter } : {}),
    })),
  });
}

function encodeExamToCode(exam) {
  const bytes = new TextEncoder().encode(encodeExamPayload(exam));
  return 'QM1:' + bytesToBase64(bytes);
}

async function encodeExamToCodeAsync(exam) {
  const bytes = new TextEncoder().encode(encodeExamPayload(exam));
  if (typeof CompressionStream !== 'undefined') {
    try {
      const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
      const compressed = new Uint8Array(await new Response(stream).arrayBuffer());
      return 'QM2:' + bytesToBase64(compressed);
    } catch (e) {}
  }
  return 'QM1:' + bytesToBase64(bytes);
}

async function decodeExamFromCodeAsync(code) {
  const trimmed = String(code || '').trim();
  if (trimmed.startsWith('QM2:')) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('Trình duyệt này chưa hỗ trợ giải nén mã QM2.');
    }
    const compressed = base64ToBytes(trimmed.slice(4));
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
    const jsonStr = await new Response(stream).text();
    return buildDecodedExamObject(JSON.parse(jsonStr));
  }
  if (trimmed.startsWith('QM1:')) {
    const bytes = base64ToBytes(trimmed.slice(4));
    const jsonStr = new TextDecoder().decode(bytes);
    return buildDecodedExamObject(JSON.parse(jsonStr));
  }
  return null;
}

function HighlightText({ text, query }) {
  if (!query || !query.trim()) return text;
  const escaped = query.trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const parts = String(text || '').split(new RegExp(`(${escaped})`, 'gi'));
  return parts.map((part, i) =>
    part.toLowerCase() === query.trim().toLowerCase() ? (
      <mark
        key={i}
        className="bg-amber-300 dark:bg-amber-500/40 text-slate-900 dark:text-amber-100 px-0.5 rounded"
      >
        {part}
      </mark>
    ) : (
      part
    )
  );
}

// Phân tích văn bản đề thi (hỗ trợ cả HTML từ DOCX và Text/TXT)
function parseRawQuizText(rawInput, isHtml = false) {
  const letters = ['A', 'B', 'C', 'D'];
  let entries = []; // { html, text }

  if (isHtml) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(rawInput, 'text/html');
    const blocks = Array.from(doc.body.querySelectorAll('p, li, div, tr'));
    if (blocks.length > 0) {
      entries = blocks
        .map((el) => ({ html: el.innerHTML.trim(), text: (el.textContent || '').replace(/\u00a0/g, ' ').trim() }))
        .filter((e) => e.text.length > 0);
    } else {
      entries = (doc.body.textContent || '')
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean)
        .map((t) => ({ html: t, text: t }));
    }
  } else {
    entries = String(rawInput || '')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean)
      .map((t) => ({ html: t, text: t }));
  }

  const questions = [];
  let current = null;

  const pushCurrent = () => {
    if (!current || current.options.length < 2) return;
    while (current.options.length < 4) current.options.push(`Lựa chọn ${current.options.length + 1}`);
    questions.push(current);
  };

  for (const entry of entries) {
    const line = entry.text;
    const html = entry.html;

    // Bắt bảng đáp án cuối đề dạng: "1-A 2-B 3.C" hoặc "1A 2B"
    const keyPairs = Array.from(line.matchAll(/(?:^|\s)(\d{1,3})\s*[-.:)]?\s*([A-D])(?=\s|,|;|$)/gi));
    if (
      keyPairs.length >= 2 &&
      (questions.length > 0 || (current && current.options.length >= 2)) &&
      !/^(?:Câu|Question)\s*\d+/i.test(line)
    ) {
      pushCurrent();
      current = null;
      keyPairs.forEach((m) => {
        const qNum = Number(m[1]) - 1;
        const ansIdx = letters.indexOf(m[2].toUpperCase());
        if (questions[qNum] && !questions[qNum].hasDetectedAnswer && ansIdx >= 0) {
          questions[qNum].correctIndex = ansIdx;
          questions[qNum].hasDetectedAnswer = true;
          questions[qNum].detectedBy = 'key';
        }
      });
      continue;
    }

    const qMatch = line.match(/^(?:(?:Câu|Question)\s*\d+[:.)]?|\d+[:.)])\s*(.+)/i);
    if (qMatch && !/^\d+[.,]\d/.test(line)) {
      pushCurrent();
      current = {
        id: `parse-${Date.now()}-${questions.length}-${Math.random().toString(36).slice(2, 5)}`,
        question: qMatch[1].trim(),
        options: [],
        correctIndex: 0,
        hasDetectedAnswer: false,
        detectedBy: null, // 'bold' | 'italic' | 'highlight' | 'asterisk' | 'key' | 'ai'
        level: null,
        levelClassified: false,
        explanation: '',
      };
      continue;
    }

    if (!current) continue;

    // Hỗ trợ nhiều đáp án nằm ngang trên cùng 1 dòng (VD: "A. ...   B. ...   C. ...   D. ...")
    const inlineMatches = Array.from(
      line.matchAll(/(?:^|\s{2,}|\t)(\*?)([A-D])[:.)]\s*([^\t]+?)(?=(?:\s{2,}|\t)\*?[A-D][:.)]|$)/gi)
    );
    if (inlineMatches.length >= 2) {
      inlineMatches.forEach((m) => {
        const hasLeadingStar = Boolean(m[1]);
        const idx = letters.indexOf(m[2].toUpperCase());
        let optText = m[3].trim();
        let marker = hasLeadingStar ? 'asterisk' : null;
        if (optText.startsWith('*') || optText.endsWith('*')) {
          marker = 'asterisk';
          optText = optText.replace(/^\*+|\*+$/g, '').trim();
        }
        if (/\*\*.+\*\*/.test(optText)) {
          marker = marker || 'bold';
          optText = optText.replace(/\*\*(.+?)\*\*/g, '$1').trim();
        }
        if (idx >= 0) {
          current.options[idx] = optText;
          if (marker && !current.hasDetectedAnswer) {
            current.correctIndex = idx;
            current.hasDetectedAnswer = true;
            current.detectedBy = marker;
          }
        }
      });
      continue;
    }

    // Kiểm tra đáp án có thể bắt đầu bằng dấu * (VD: *A. Hà Nội)
    const optMatch = line.match(/^(\*?)\s*([A-D])[:.)]\s*(.+)/i);
    if (optMatch) {
      const hasLeadingStar = Boolean(optMatch[1]);
      const idx = letters.indexOf(optMatch[2].toUpperCase());
      let optText = optMatch[3].trim();
      const targetIdx = idx >= 0 ? idx : current.options.length;

      // Kiểm tra các dấu hiệu nhận diện đáp án
      let marker = hasLeadingStar ? 'asterisk' : detectFormattedMarker(html, line);
      if (optText.startsWith('*') || optText.endsWith('*')) {
        marker = 'asterisk';
        optText = optText.replace(/^\*+|\*+$/g, '').trim();
      }
      optText = optText.replace(/\*\*(.+?)\*\*/g, '$1').trim();

      current.options[targetIdx] = optText;
      if (marker && !current.hasDetectedAnswer) {
        current.correctIndex = targetIdx;
        current.hasDetectedAnswer = true;
        current.detectedBy = marker;
      }
      continue;
    }

    const ansMatch = line.match(/^(?:Đáp án|Answer|Key)[:\s]*([A-D])/i);
    if (ansMatch) {
      current.correctIndex = letters.indexOf(ansMatch[1].toUpperCase());
      current.hasDetectedAnswer = true;
      current.detectedBy = 'key';
      continue;
    }

    const expMatch = line.match(/^(?:Giải thích|Explanation)[:\s]*(.+)/i);
    if (expMatch) {
      current.explanation = expMatch[1].trim();
      continue;
    }

    if (current.options.length === 0) {
      current.question += ' ' + line;
    }
  }

  pushCurrent();
  return questions;
}

// ==========================================
// 5. COMPONENT CHÍNH
// ==========================================
const LETTERS = ['A', 'B', 'C', 'D'];
function normalizeQuestionKey(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/^(?:câu|question)\s*\d+[:.)]\s*/i, '')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}
function normalizeUnitLabel(q) {
  const raw = String(q?.unitLabel || q?.chapter || '').trim();
  return raw;
}

function detectExamUnitMode(questions = [], hint = 'auto') {
  if (hint === 'chapter' || hint === 'lesson') return hint;
  let ch = 0;
  let ls = 0;
  questions.forEach((q) => {
    if (q?.unitType === 'chapter') ch += 1;
    else if (q?.unitType === 'lesson') ls += 1;
    else {
      const label = normalizeUnitLabel(q).toLowerCase();
      if (/^bài\b/i.test(label)) ls += 1;
      else if (/^(chương|phần|chuyên đề)\b/i.test(label)) ch += 1;
    }
  });
  if (ls > ch) return 'lesson';
  if (ch > 0) return 'chapter';
  return 'mixed';
}

function buildUnitSummary(questions = []) {
  const map = new Map();
  questions.forEach((q) => {
    const label = normalizeUnitLabel(q);
    if (!label) return;
    map.set(label, (map.get(label) || 0) + 1);
  });
  return Array.from(map.entries()).map(([label, count]) => ({ label, count }));
}
export default function App() {
    // Giao diện & điều hướng
  const [darkMode, setDarkMode] = useState(true);
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);
  const [activeTab, setActiveTab] = useState('kho-de'); // 'kho-de' | 'nhap-de' | 'lam-bai' | 'thong-ke'
  const [clock, setClock] = useState(new Date());
  const [showScrollTop, setShowScrollTop] = useState(false);

 // Đăng nhập & phân quyền Chủ / Khách (Bắt buộc tài khoản + mật khẩu)
  const [userRole, setUserRole] = useState(null); // null | 'owner' | 'guest'
  const [currentUsername, setCurrentUsername] = useState('');
  const [allowedSubjects, setAllowedSubjects] = useState([]);
// tên tài khoản đang đăng nhập
  const [loginUsername, setLoginUsername] = useState('');
  const [loginPassword, setLoginPassword] = useState('');
  const [loginError, setLoginError] = useState('');
  const [isLoggingIn, setIsLoggingIn] = useState(false);

  // Tài khoản Chủ đọc từ env (không hardcode mật khẩu trong mã nguồn).
  // Khuyến nghị dùng Firebase Authentication (Email/Password) thay cho biến NEXT_PUBLIC_*.
  const OWNER_ACCOUNTS = useMemo(() => getEnvOwnerAccounts(), []);
  const OWNER_EMAIL_ALLOWLIST = useMemo(() => getOwnerAllowlist(), []);

  // Toast thông báo (thay thế alert, dùng ref hủy timer cũ tránh race condition)
  const [toast, setToast] = useState(null);
  const toastTimerRef = useRef(null);
  const showToast = useCallback((message, type = 'info') => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    setToast({ message, type, id: Date.now() });
    toastTimerRef.current = setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 3200);
  }, []);
  useEffect(() => () => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
  }, []);

  // Firebase state
  const [user, setUser] = useState(null);
 const [isOnline, setIsOnline] = useState(true);
  const [leaderboard, setLeaderboard] = useState(INITIAL_LEADERBOARD);
  const [playerName, setPlayerName] = useState('Thí sinh');

  // Kho đề thi & tìm kiếm
  const [exams, setExams] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem('quizmaster_portable_exams') || '[]');
      if (Array.isArray(saved) && saved.length > 0) {
        const ids = new Set(saved.map((e) => e.id));
        return [...saved, ...INITIAL_EXAMS.filter((e) => !ids.has(e.id))];
      }
    } catch (e) {}
    return INITIAL_EXAMS;
  });
  const [searchQuery, setSearchQuery] = useState('');
  const [subjectFilter, setSubjectFilter] = useState('Tất cả môn học');
  const [selectedExamIds, setSelectedExamIds] = useState([]);

  // Modal state
  const [previewExam, setPreviewExam] = useState(null);
  const [editExamModal, setEditExamModal] = useState(null); // { id, title, subject }
  const [deleteExamModal, setDeleteExamModal] = useState(null);
  const [confirmQuizAction, setConfirmQuizAction] = useState(null); // 'submit' | 'exit'
  const [configModal, setConfigModal] = useState(null); // { title, questions: [] }
  const [shareModal, setShareModal] = useState(null); // { title, url, shareId, portableCode, isOnlineSaved, loading }
  const [localSharedExams, setLocalSharedExams] = useState({});
  const [copiedShareUrl, setCopiedShareUrl] = useState(false);
  const [copiedShareId, setCopiedShareId] = useState(false);
  const [copiedPortable, setCopiedPortable] = useState(false);
  const [shareCodeInput, setShareCodeInput] = useState('');
  const [isLoadingShareCode, setIsLoadingShareCode] = useState(false);

  // Cấu hình bài làm
  const [quizConfig, setQuizConfig] = useState({
    mode: 'practice', // 'practice' | 'exam'
    order: 'original', // 'original' | 'random' | 'level'
    count: 'all', // number | 'all'
    useAI: true,
  });

  // Trạng thái đang làm bài
  const [activeQuiz, setActiveQuiz] = useState(null);
const [quizViewMode, setQuizViewMode] = useState('scroll'); // 'scroll' (cuộn dọc) | 'single' (từng câu)
const [matrixPosition, setMatrixPosition] = useState('right'); // giữ lại để chừa lề mặc định
  const [matrixCoords, setMatrixCoords] = useState({ x: null, y: null }); // tọa độ kéo thả tự do
  const [isDraggingMatrix, setIsDraggingMatrix] = useState(false);
  const [quizFontSize, setQuizFontSize] = useState(16); // cỡ chữ câu hỏi & đáp án (px)
  const dragOffsetRef = useRef({ dx: 0, dy: 0 });

  // Xử lý kéo thả mượt trên cả chuột & cảm ứng điện thoại
  const handleMatrixPointerDown = (e) => {
    const panel = e.currentTarget.closest('aside');
    if (!panel) return;
    const rect = panel.getBoundingClientRect();
    dragOffsetRef.current = {
      dx: e.clientX - rect.left,
      dy: e.clientY - rect.top,
    };
    setIsDraggingMatrix(true);
    setMatrixCoords({ x: rect.left, y: rect.top });
  };

  useEffect(() => {
    if (!isDraggingMatrix) return;

    const computeSnapZone = (x, y) => {
      if (y < window.innerHeight * 0.18) return 'top';
      if (y > window.innerHeight * 0.75) return 'bottom';
      if (x < window.innerWidth / 2) return 'left';
      return 'right';
    };

    const handleMove = (e) => {
      const nextX = Math.max(8, Math.min(window.innerWidth - 100, e.clientX - dragOffsetRef.current.dx));
      const nextY = Math.max(8, Math.min(window.innerHeight - 50, e.clientY - dragOffsetRef.current.dy));
      setMatrixCoords({ x: nextX, y: nextY });
    };

    const handleUp = () => {
      setMatrixCoords((curr) => {
        if (curr.x !== null && curr.y !== null) {
          const zone = computeSnapZone(curr.x, curr.y);
          setMatrixPosition(zone);
          if (zone === 'top' || zone === 'bottom') {
            return { x: null, y: null };
          }
        }
        return curr;
      });
      setIsDraggingMatrix(false);
    };

    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleUp);
    window.addEventListener('pointercancel', handleUp);
    return () => {
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleUp);
      window.removeEventListener('pointercancel', handleUp);
    };
  }, [isDraggingMatrix]);
  // activeQuiz: { title, mode, useAI, questions: [], answers: { [qIdx]: optIdx }, currentIndex, elapsedSeconds, submitted, savedToLB }
  const [aiExplanations, setAiExplanations] = useState({}); // { [qId]: string }
  const [loadingAIExplain, setLoadingAIExplain] = useState(null); // qId

  // Lịch sử làm bài cục bộ (tự lưu localStorage)
  const [history, setHistory] = useState(() => {
    if (typeof window === 'undefined') return [];
    try {
      const saved = JSON.parse(localStorage.getItem('quizmaster_history') || '[]');
      return Array.isArray(saved) ? saved : [];
    } catch (e) {
      return [];
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem('quizmaster_history', JSON.stringify(history.slice(0, 100)));
    } catch (e) {}
  }, [history]);

  // Modal sửa từng câu hỏi (trong Kho Đề hoặc Bản nháp) & đặt lại mật khẩu Khách
  const [editQuestionModal, setEditQuestionModal] = useState(null);
  // { source: 'draft' | 'exam', examId?, index, question, options, correctIndex, level, explanation, unitLabel }
  const [resetPassModal, setResetPassModal] = useState(null); // { username, displayName, newPass }
  const [isTruncatedWarning, setIsTruncatedWarning] = useState(false);

  // Nhập đề & tạo câu hỏi AI
  const [importMode, setImportMode] = useState('ai'); // 'ai' | 'text'
  const [aiForm, setAiForm] = useState({
    title: 'Đề luyện tập AI',
    subject: 'Toán học',
    topic: 'Hàm số mũ và Logarit',
    count: 5,
    difficultyNote: '40% Nhận biết, 40% Thông hiểu, 20% Vận dụng',
  });
  const [isGeneratingAI, setIsGeneratingAI] = useState(false);
  const [isParsingFile, setIsParsingFile] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [rawText, setRawText] = useState('');
  const [importTitle, setImportTitle] = useState('');
  const [importSubject, setImportSubject] = useState('Toán học');
  const [draftQuestions, setDraftQuestions] = useState([]);
  const [lectureTitle, setLectureTitle] = useState('');
const [lectureSubject, setLectureSubject] = useState('Tổng hợp');
const [lectureCount, setLectureCount] = useState(10);
const [lectureScope, setLectureScope] = useState('strict'); // 'strict' | 'expand'
const [lectureFillWithAI, setLectureFillWithAI] = useState(false); // false: chỉ lấy tối đa số câu trích được | true: AI bổ sung nếu thiếu
const [aiFillIfShort, setAiFillIfShort] = useState(false); // dùng cho chế độ tạo AI theo chủ đề
const [lectureStructureHint, setLectureStructureHint] = useState('auto'); // 'auto' | 'chapter' | 'lesson'
const [lectureFile, setLectureFile] = useState(null);
const [lectureNotes, setLectureNotes] = useState('');
const [isGeneratingLecture, setIsGeneratingLecture] = useState(false);
const lectureInputRef = useRef(null);

const [selectedUnits, setSelectedUnits] = useState([]); // [] = tất cả
  const [isClassifyingLevels, setIsClassifyingLevels] = useState(false);
  const [duplicateModal, setDuplicateModal] = useState(null);
// { matches: [{ draftIdx, existingExamTitle, existingSubject }], pendingQuestions }
  const handleClassifyDraftLevels = async () => {
    if (draftQuestions.length === 0 || isClassifyingLevels) return;
    setIsClassifyingLevels(true);
    try {
      const chunkSize = 25;
      const updated = [...draftQuestions];

      for (let start = 0; start < updated.length; start += chunkSize) {
        const slice = updated.slice(start, start + chunkSize);
        const payload = {
          contents: [{
            parts: [{
              text: `Phân loại từng câu hỏi sau vào đúng 1 mức độ: "nb" (Nhận biết), "th" (Thông hiểu), "vd" (Vận dụng). Chỉ trả về JSON array gồm { index, level } theo đúng index đầu vào.\n${JSON.stringify(
                slice.map((q, i) => ({ index: i, question: q.question, options: q.options }))
              )}`,
            }],
          }],
          generationConfig: {
            responseMimeType: 'application/json',
            responseSchema: {
              type: 'ARRAY',
              items: {
                type: 'OBJECT',
                properties: {
                  index: { type: 'INTEGER' },
                  level: { type: 'STRING' },
                },
                propertyOrdering: ['index', 'level'],
              },
            },
          },
        };

        const res = await callGeminiWithBackoff(payload);
        const list = safeParseGeminiJSON(res, 'Không thể đọc kết quả phân loại từ AI.');
        if (Array.isArray(list)) {
          list.forEach((item) => {
            const targetIdx = start + Number(item.index);
            if (updated[targetIdx] && ['nb', 'th', 'vd'].includes(item.level)) {
              updated[targetIdx] = {
                ...updated[targetIdx],
                level: item.level,
                levelClassified: true,
              };
            }
          });
        }
      }

      setDraftQuestions(updated);
      showToast('Đã phân loại xong Nhận biết / Thông hiểu / Vận dụng!', 'success');
    } catch (err) {
      showToast('Không thể phân loại mức độ lúc này. Vui lòng thử lại.', 'error');
    } finally {
      setIsClassifyingLevels(false);
    }
  };
  const fileInputRef = useRef(null);
  const processUploadedFile = async (file) => {
    if (!file) return;
    if (!importTitle) setImportTitle(file.name.replace(/\.[^.]+$/, ''));
    setIsParsingFile(true);
    try {
      const extracted = await extractContentFromFile(file);
      const isHtml = extracted.type === 'html';
      if (!isHtml) {
        setRawText(extracted.content);
      } else {
        const parsedDoc = new DOMParser().parseFromString(extracted.content, 'text/html');
        setRawText(parsedDoc.body?.textContent || '');
      }

      let parsed = parseRawQuizText(extracted.content, isHtml);
      if (parsed.length === 0) {
        showToast('Chưa tách được câu hỏi tự động. Hãy kiểm tra định dạng "Câu 1: ... A. ... B. ...".', 'info');
        setIsParsingFile(false);
        return;
      }

      const detectedCount = parsed.filter((q) => q.hasDetectedAnswer).length;
      const missingIndices = parsed
        .map((q, i) => (!q.hasDetectedAnswer ? i : -1))
        .filter((i) => i !== -1);

      if (missingIndices.length > 0) {
        showToast(
          `Đã tách ${parsed.length} câu (${detectedCount} câu tự nhận diện đáp án). Đang dùng AI nhận diện ${missingIndices.length} câu còn lại...`,
          'info'
        );
        try {
          const toDetect = missingIndices.map((i) => parsed[i]);
          const aiResults = await detectMissingAnswersWithGemini(toDetect);
          const mapByLocalIdx = {};
          aiResults.forEach((r) => {
            if (typeof r.index === 'number') mapByLocalIdx[r.index] = r;
          });
          parsed = parsed.map((q, globalIdx) => {
            const localIdx = missingIndices.indexOf(globalIdx);
            if (localIdx !== -1 && mapByLocalIdx[localIdx]) {
              const r = mapByLocalIdx[localIdx];
              const validLevel = ['nb', 'th', 'vd'].includes(r.level) ? r.level : q.level;
              return {
                ...q,
                correctIndex: typeof r.correctIndex === 'number' && r.correctIndex >= 0 && r.correctIndex <= 3 ? r.correctIndex : q.correctIndex,
                level: validLevel,
                levelClassified: Boolean(validLevel),
                explanation: q.explanation || r.explanation || '',
                hasDetectedAnswer: true,
                detectedBy: 'ai',
              };
            }
            return q;
          });
          showToast(`Hoàn tất! Đã nhận diện ${detectedCount} câu theo định dạng & ${missingIndices.length} câu bằng AI.`, 'success');
        } catch (err) {
          showToast(`Đã tách ${parsed.length} câu. Chưa gọi được Gemini AI để đoán đáp án còn thiếu.`, 'info');
        }
      } else {
        showToast(`Tuyệt vời! Đã tách và tự nhận diện đáp án cho cả ${parsed.length} câu hỏi.`, 'success');
      }

      setDraftQuestions(parsed);
    } catch (err) {
      showToast('Không thể đọc tệp này. Hãy thử tệp .docx, .pdf hoặc .txt hợp lệ.', 'error');
    } finally {
      setIsParsingFile(false);
    }
  };

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (file) processUploadedFile(file);
    e.target.value = '';
  };

  const handleDropFile = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) processUploadedFile(file);
  };

   const handleParseText = async () => {
    if (!rawText.trim()) {
      showToast('Vui lòng dán nội dung đề thi trước!', 'error');
      return;
    }
    setIsParsingFile(true);
    try {
      
const smartQuestions = await parseAndAnalyzeQuizWithGemini(rawText);
      if (smartQuestions.length > 0) {
        setDraftQuestions(smartQuestions);
        showToast(`✨ AI đã phân tích thông minh ${smartQuestions.length} câu hỏi!`, 'success');
        return;
      }
    } catch (err) {
      showToast('AI bận, đang chuyển sang bộ tách tự động cơ bản...', 'info');
    } finally {
      setIsParsingFile(false);
    }

    const parsed = parseRawQuizText(rawText, false);
    if (parsed.length === 0) {
      showToast('Chưa tìm thấy câu hỏi hợp lệ.', 'error');
      return;
    }
    setDraftQuestions(parsed);
    showToast(`Đã tách cơ bản ${parsed.length} câu hỏi.`, 'success');
  };

  // Đồng hồ thời gian thực & trạng thái mạng
  useEffect(() => {
    const timer = setInterval(() => setClock(new Date()), 1000);
    const goOnline = () => setIsOnline(true);
    const goOffline = () => setIsOnline(false);
    window.addEventListener('online', goOnline);
    window.addEventListener('offline', goOffline);
    return () => {
      clearInterval(timer);
      window.removeEventListener('online', goOnline);
      window.removeEventListener('offline', goOffline);
    };
  }, []);

  useEffect(() => {
    const handleScroll = () => setShowScrollTop(window.scrollY > 240);
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  // Firebase Auth (RULE 3)
  useEffect(() => {
    if (!isFirebaseConfigured || !auth) return;
    const initAuth = async () => {
      try {
        if (typeof __initial_auth_token !== 'undefined' && __initial_auth_token) {
          await signInWithCustomToken(auth, __initial_auth_token);
        } else {
          await signInAnonymously(auth);
        }
      } catch (e) {
        console.debug('Firebase auth fallback to local');
      }
    };
    initAuth();
    const unsub = onAuthStateChanged(auth, setUser);
    return () => unsub();
  }, []);

  // Firebase Leaderboard Snapshot (giới hạn 100 bản ghi mới/cao nhất)
  useEffect(() => {
    if (!isFirebaseConfigured || !db || !user) return;
    const colRef = query(collection(db, 'artifacts', appId, 'public', 'data', 'leaderboard'), limit(100));
    const unsub = onSnapshot(
      colRef,
      (snapshot) => {
        const rows = snapshot.docs.map((d) => ({ id: d.id, ...d.data() }));
        if (rows.length > 0) {
          setLeaderboard(sortLeaderboard(rows));
        }
      },
      (err) => {
        console.debug('Leaderboard snapshot error:', err);
      }
    );
    return () => unsub();
  }, [user]);

  // Firebase Public Exams Real-time Snapshot (đồng bộ cả khi Chủ xóa hết đề trên đám mây)
  useEffect(() => {
    if (!isFirebaseConfigured || !db || !user) return;
    const colRef = query(collection(db, 'artifacts', appId, 'public', 'data', 'public_exams'), limit(200));
    const unsub = onSnapshot(
      colRef,
      (snapshot) => {
        const rows = snapshot.docs.map((d) => ({ id: d.id, ...d.data() }));
        rows.sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
        setExams((prev) => {
          let localPortables = [];
          try {
            localPortables = JSON.parse(localStorage.getItem('quizmaster_portable_exams') || '[]');
          } catch (e) {}
          const remoteIds = new Set(rows.map((r) => r.id));
          const keptLocal = [
            ...localPortables,
            ...prev.filter((p) => String(p.id).startsWith('portable-') || String(p.id).startsWith('shared-')),
          ].filter((item, idx, arr) => !remoteIds.has(item.id) && arr.findIndex((x) => x.id === item.id) === idx);
          return [...keptLocal, ...rows];
        });
      },
      (err) => {
        console.debug('Public exams snapshot error:', err);
      }
    );
    return () => unsub();
  }, [user]);

// State quản lý tài khoản Khách (chỉ dành cho Chủ)
  const [guestAccounts, setGuestAccounts] = useState([]);
  const [newGuestUser, setNewGuestUser] = useState('');
  const [newGuestPass, setNewGuestPass] = useState('');
  const [newGuestName, setNewGuestName] = useState('');

  // Tải danh sách tài khoản Khách từ Firestore (khi là Chủ)
  useEffect(() => {
    if (!isFirebaseConfigured || !db || !user || userRole !== 'owner') return;
    const colRef = query(collection(db, 'artifacts', appId, 'public', 'data', 'guest_accounts'), limit(200));
    const unsub = onSnapshot(
      colRef,
      (snapshot) => {
        const rows = snapshot.docs.map((d) => ({ id: d.id, ...d.data() }));
        rows.sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
        setGuestAccounts(rows);
      },
      (err) => {
        console.debug('Guest accounts snapshot error:', err);
        showToast('Không thể đọc danh sách tài khoản Khách (kiểm tra quyền Firestore).', 'error');
      }
    );
    return () => unsub();
  }, [user, userRole, showToast]);

  // Đăng nhập thống nhất (Bắt buộc Tên tài khoản + Mật khẩu)
  const handleUnifiedLogin = async (e) => {
    if (e) e.preventDefault();
    setLoginError('');
    const uname = loginUsername.trim().toLowerCase();
    const pwd = loginPassword.trim();

    if (!uname || !pwd) {
      setLoginError('Vui lòng nhập đầy đủ Tên tài khoản và Mật khẩu.');
      return;
    }

    setIsLoggingIn(true);
    try {
     // 1. Tài khoản Chủ (hỗ trợ nhiều tài khoản)
const matchedOwner = OWNER_ACCOUNTS.find(
  (acc) => acc.username.trim().toLowerCase() === uname && acc.password === pwd
);
if (matchedOwner) {
  if (isFirebaseConfigured && auth && !auth.currentUser) {
    await signInAnonymously(auth);
  }
  setUserRole('owner');
  setCurrentUsername(matchedOwner.username);
  setActiveTab('kho-de');
  showToast(`Đăng nhập ${matchedOwner.displayName} thành công!`, 'success');
  return;
}

      // 2. Đăng nhập bằng Email/Password Firebase cho Chủ (có hỗ trợ allowlist NEXT_PUBLIC_OWNER_EMAILS)
      if (uname.includes('@') && isFirebaseConfigured && auth) {
        try {
          await signInWithEmailAndPassword(auth, uname, pwd);
          if (OWNER_EMAIL_ALLOWLIST.length > 0 && !OWNER_EMAIL_ALLOWLIST.includes(uname)) {
            await signOut(auth).catch(() => {});
            setLoginError('Email này không nằm trong danh sách tài khoản Chủ được phép.');
            return;
          }
          setUserRole('owner');
          setCurrentUsername(uname);
          setActiveTab('kho-de');
          showToast('Đăng nhập Tài khoản Chủ (Email) thành công!', 'success');
          return;
        } catch (err) {}
      }

      // 3. Tài khoản Khách do Chủ cấp trên Firestore (xác minh SHA-256 hash + salt)
      if (isFirebaseConfigured && db) {
        if (auth && !auth.currentUser) {
          await signInAnonymously(auth);
        }
        const guestRef = doc(db, 'artifacts', appId, 'public', 'data', 'guest_accounts', uname);
        const snap = await getDoc(guestRef);
        if (snap.exists()) {
          const data = snap.data();
          const check = await verifyGuestPassword(data, pwd);
          if (check.ok) {
            setUserRole('guest');
            setCurrentUsername(data.username);
            setAllowedSubjects(Array.isArray(data.allowedSubjects) ? data.allowedSubjects : []);
            setActiveTab('kho-de');
            showToast(`Chào mừng ${data.displayName || uname}!`, 'success');
            return;
          }
        }
      }

      setLoginError('Tên tài khoản hoặc mật khẩu không đúng.');
    } catch (err) {
      setLoginError('Lỗi kết nối xác thực. Vui lòng thử lại.');
    } finally {
      setIsLoggingIn(false);
    }
  };

  // Chủ tạo tài khoản Khách mới
  const handleCreateGuestAccount = async (e) => {
    e.preventDefault();
    const cleanUser = newGuestUser.trim().toLowerCase().replace(/\s+/g, '');
    if (!cleanUser || !newGuestPass.trim()) {
      showToast('Vui lòng nhập đủ tên đăng nhập và mật khẩu!', 'error');
      return;
    }
    if (!isFirebaseConfigured || !db) {
      showToast('Chưa kết nối Firebase.', 'error');
      return;
    }
    try {
      const salt = generateSalt(16);
      const passwordHash = await hashPassword(newGuestPass.trim(), salt);
      await setDoc(doc(db, 'artifacts', appId, 'public', 'data', 'guest_accounts', cleanUser), {
        username: cleanUser,
        passwordHash,
        passwordSalt: salt,
        allowedSubjects: [],
        displayName: newGuestName.trim() || cleanUser,
        createdAt: Date.now(),
      });
      setNewGuestUser('');
      setNewGuestPass('');
      setNewGuestName('');
      showToast(`Đã tạo tài khoản khách "${cleanUser}" (đã mã hóa mật khẩu)!`, 'success');
    } catch (err) {
      showToast('Không thể tạo tài khoản khách.', 'error');
    }
  };

  // Chủ đặt lại mật khẩu Khách (lưu dạng SHA-256 + salt)
  const handleResetGuestPassword = async (e) => {
    e.preventDefault();
    if (!resetPassModal || !resetPassModal.newPass.trim()) {
      showToast('Vui lòng nhập mật khẩu mới!', 'error');
      return;
    }
    if (!isFirebaseConfigured || !db || userRole !== 'owner') return;
    try {
      const salt = generateSalt(16);
      const passwordHash = await hashPassword(resetPassModal.newPass.trim(), salt);
      await updateDoc(
        doc(db, 'artifacts', appId, 'public', 'data', 'guest_accounts', resetPassModal.username),
        { passwordHash, passwordSalt: salt, password: null }
      );
      showToast(`Đã đặt lại mật khẩu cho "${resetPassModal.username}"!`, 'success');
      setResetPassModal(null);
    } catch (err) {
      showToast('Không thể đặt lại mật khẩu.', 'error');
    }
  };

  // Chủ xóa tài khoản Khách
  const handleDeleteGuestAccount = async (uname) => {
    if (!isFirebaseConfigured || !db) return;
    try {
      await deleteDoc(doc(db, 'artifacts', appId, 'public', 'data', 'guest_accounts', uname));
      showToast(`Đã xóa tài khoản "${uname}".`, 'info');
    } catch (err) {
      showToast('Không thể xóa tài khoản.', 'error');
    }
  };
  // Chủ bật/tắt môn học được phép xem cho từng tài khoản Khách
  const handleToggleGuestSubject = async (acc, subject) => {
    if (!isFirebaseConfigured || !db) return;
    const current = Array.isArray(acc.allowedSubjects) ? acc.allowedSubjects : [];
    const updated = current.includes(subject)
      ? current.filter((s) => s !== subject)
      : [...current, subject];
    try {
      await updateDoc(
        doc(db, 'artifacts', appId, 'public', 'data', 'guest_accounts', acc.username),
        { allowedSubjects: updated }
      );
      showToast(`Đã cập nhật quyền môn học cho "${acc.username}"!`, 'success');
    } catch (err) {
      showToast('Không thể cập nhật quyền môn học.', 'error');
    }
  };

  const handleLogoutRole = async () => {
    setUserRole(null);
    setCurrentUsername('');
    setAllowedSubjects([]);
    setGuestAccounts([]);
    setDraftQuestions([]);
    setPreviewExam(null);
    setEditExamModal(null);
    setEditQuestionModal(null);
    setShareModal(null);
    setConfigModal(null);
    setResetPassModal(null);
    setLoginUsername('');
    setLoginPassword('');
    setLoginError('');
    setActiveTab('kho-de');
    setActiveQuiz(null);
    if (isFirebaseConfigured && auth?.currentUser && !auth.currentUser.isAnonymous) {
      try {
        await signOut(auth);
        await signInAnonymously(auth);
      } catch (e) {}
    }
  };

 const examsRef = useRef(exams);
  useEffect(() => {
    examsRef.current = exams;
  }, [exams]);

  const openedSharedRef = useRef(false);

  // Tự động đọc tham số ?exam=... hoặc #exam=... khi người nhận mở link chia sẻ
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const hashMatch = window.location.hash.match(/exam=([^&]+)/);
    const sharedId = params.get('exam') || (hashMatch ? decodeURIComponent(hashMatch[1]) : null);
    if (!sharedId || openedSharedRef.current) return;

    const localFound = examsRef.current.find((e) => e.id === sharedId);
    if (localFound) {
      openedSharedRef.current = true;
      queueMicrotask(() => {
        setConfigModal({ title: localFound.title, questions: localFound.questions });
        showToast(`Đã mở đề chia sẻ: "${localFound.title}"`, 'success');
      });
      return;
    }

    if (!isFirebaseConfigured || !db || !user) return;
    let cancelled = false;

    const fetchSharedExam = async () => {
      try {
        const snap = await getDoc(
          doc(db, 'artifacts', appId, 'public', 'data', 'shared_exams', sharedId)
        );
        if (cancelled) return;
        if (snap.exists()) {
          const data = snap.data();
          const loadedExam = {
            id: `shared-${snap.id}`,
            title: data.title || 'Đề thi được chia sẻ',
            subject: data.subject || 'Tổng hợp',
            createdAt: Date.now(),
            questions: Array.isArray(data.questions) ? data.questions : [],
          };
          openedSharedRef.current = true;
          setExams((prev) =>
            prev.some((e) => e.id === loadedExam.id) ? prev : [loadedExam, ...prev]
          );
          setConfigModal({ title: loadedExam.title, questions: loadedExam.questions });
          showToast(`Đã tải đề chia sẻ "${loadedExam.title}" từ đám mây!`, 'success');
        } else {
          showToast('Không tìm thấy đề chia sẻ từ liên kết này.', 'error');
        }
      } catch {
        if (!cancelled) {
          showToast('Không thể tải đề chia sẻ lúc này.', 'error');
        }
      }
    };

    fetchSharedExam();
    return () => {
      cancelled = true;
    };
  }, [user, showToast]);

// Đồng hồ đếm thời gian làm bài
  const hasActiveQuiz = Boolean(activeQuiz);
  const isQuizSubmitted = Boolean(activeQuiz?.submitted);

  useEffect(() => {
    if (!hasActiveQuiz || isQuizSubmitted) return;
    const timer = setInterval(() => {
      setActiveQuiz((prev) =>
        prev && !prev.submitted
          ? { ...prev, elapsedSeconds: prev.elapsedSeconds + 1 }
          : prev
      );
    }, 1000);
    return () => clearInterval(timer);
  }, [hasActiveQuiz, isQuizSubmitted]);
  // ==========================================
  // DANH SÁCH MÔN HỌC & LỌC ĐỀ THI
  // ==========================================
  const allSubjects = useMemo(() => {
    const set = new Set(exams.map((e) => e.subject));
    return ['Tất cả môn học', ...Array.from(set)];
  }, [exams]);

  const filteredExams = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return exams.filter((exam) => {
       // Nếu là Khách -> chỉ hiện đề thuộc môn đã được Chủ cấp quyền
      if (userRole === 'guest' && !allowedSubjects.includes(exam.subject)) {
        return false;
      }
      const matchSubject = subjectFilter === 'Tất cả môn học' || exam.subject === subjectFilter;
      if (!matchSubject) return false;
      if (!q) return true;
      const inTitle = exam.title.toLowerCase().includes(q);
      const inSubject = exam.subject.toLowerCase().includes(q);
      const inQuestions = exam.questions.some(
        (ques) =>
          ques.question.toLowerCase().includes(q) ||
          ques.options.some((opt) => opt.toLowerCase().includes(q))
      );
      return inTitle || inSubject || inQuestions;
    });
  }, [exams, subjectFilter, searchQuery, userRole, allowedSubjects]);

  // Các câu hỏi khớp từ khóa để hiển thị trực tiếp
  const matchedQuestions = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];
    const results = [];
    filteredExams.forEach((exam) => {
      exam.questions.forEach((ques) => {
        const hitQ = ques.question.toLowerCase().includes(q);
        const hitOpt = ques.options.some((opt) => opt.toLowerCase().includes(q));
        if (hitQ || hitOpt) {
          results.push({ ...ques, examTitle: exam.title, subject: exam.subject });
        }
      });
    });
    return results.slice(0, 20);
  }, [filteredExams, searchQuery]);

  // ==========================================
  // CHỌN & TRỘN NHIỀU ĐỀ THI
  // ==========================================
  const toggleSelectExam = (id) => {
    setSelectedExamIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const selectAllFiltered = () => {
    setSelectedExamIds(filteredExams.map((e) => e.id));
  };

  const deselectAll = () => {
    setSelectedExamIds([]);
  };

  const totalSelectedQuestions = useMemo(() => {
    return exams
      .filter((e) => selectedExamIds.includes(e.id))
      .reduce((sum, e) => sum + e.questions.length, 0);
  }, [exams, selectedExamIds]);

  const openSingleExamConfig = (exam) => {
    setQuizConfig({ mode: 'practice', order: 'original', count: 'all', useAI: true });
    setSelectedUnits([]);
setConfigModal({ title: exam.title, questions: exam.questions });
  };

  const openMixExamConfig = () => {
    const chosen = exams.filter((e) => selectedExamIds.includes(e.id));
    if (chosen.length === 0) {
      showToast('Hãy chọn ít nhất 1 đề thi để trộn!', 'error');
      return;
    }
    const mergedQuestions = chosen.flatMap((e) => e.questions);
    const title =
      chosen.length === 1 ? chosen[0].title : `Đề trộn (${chosen.length} bộ đề)`;
    setQuizConfig({ mode: 'practice', order: 'random', count: 'all', useAI: true });
   setSelectedUnits([]);
 setConfigModal({ title, questions: mergedQuestions });
  };

  const handleCopyFallback = async (text, onCopied = setCopiedShareUrl, label = 'liên kết chia sẻ') => {
    let success = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        success = true;
      }
    } catch (e) {
      success = false;
    }
    if (!success) {
      try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.left = '-9999px';
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        success = document.execCommand('copy');
        document.body.removeChild(ta);
      } catch (e) {
        success = false;
      }
    }
    if (success) {
      if (typeof onCopied === 'function') {
        onCopied(true);
        setTimeout(() => onCopied(false), 2500);
      }
      showToast(`Đã sao chép ${label}!`, 'success');
    } else {
      showToast(`Hãy bôi đen và sao chép ${label} trong ô bên dưới.`, 'info');
    }
    return success;
  };

  const handleShareExam = async (exam) => {
    setCopiedShareUrl(false);
    setCopiedShareId(false);
    setCopiedPortable(false);
    setShareModal({ title: exam.title, url: '', shareId: '', portableCode: '', isOnlineSaved: false, loading: true });

    let shareId = exam.id;
    let shareUrl = `${window.location.origin}${window.location.pathname}?exam=${encodeURIComponent(exam.id)}`;
    let isOnlineSaved = false;
    let portableCode = '';

    try {
      portableCode = await encodeExamToCodeAsync(exam);
    } catch (e) {
      try {
        portableCode = encodeExamToCode(exam);
      } catch (e2) {
        portableCode = '';
      }
    }

    if (isFirebaseConfigured && db && user) {
      try {
        const docRef = await addDoc(
          collection(db, 'artifacts', appId, 'public', 'data', 'shared_exams'),
          {
            title: exam.title,
            subject: exam.subject || 'Tổng hợp',
            questions: exam.questions,
            sharedBy: user.uid,
            createdAt: serverTimestamp(),
          }
        );
        shareId = docRef.id;
        shareUrl = `${window.location.origin}${window.location.pathname}?exam=${docRef.id}`;
        isOnlineSaved = true;
      } catch (err) {
        isOnlineSaved = false;
      }
    }

    // Lưu thêm vào bộ nhớ đệm trong phiên để tra cứu lại tức thì
    setLocalSharedExams((prev) => ({ ...prev, [shareId]: exam }));

    setShareModal({ title: exam.title, url: shareUrl, shareId, portableCode, isOnlineSaved, loading: false });
  };

  const handleOpenByShareCode = async (e) => {
    if (e) e.preventDefault();
    const code = shareCodeInput.trim();
    if (!code) {
      showToast('Vui lòng nhập mã chia sẻ đề thi!', 'error');
      return;
    }

    // 1. Nếu là Mã di động tự chứa (QM2: nén gzip hoặc QM1: cũ) thì giải mã mở ngay
    if (code.startsWith('QM2:') || code.startsWith('QM1:')) {
      try {
        const decodedExam = await decodeExamFromCodeAsync(code);
        if (decodedExam && decodedExam.questions.length > 0) {
          const decodedFp = examFingerprint(decodedExam);
          setExams((prev) => {
            const exists = prev.some((item) => examFingerprint(item) === decodedFp);
            return exists ? prev : [decodedExam, ...prev];
          });
          try {
            const saved = JSON.parse(localStorage.getItem('quizmaster_portable_exams') || '[]');
            const updated = [
              decodedExam,
              ...saved.filter((x) => examFingerprint(x) !== decodedFp),
            ].slice(0, 30);
            localStorage.setItem('quizmaster_portable_exams', JSON.stringify(updated));
          } catch (e) {}
          setShareCodeInput('');
          openSingleExamConfig(decodedExam);
          showToast(`Đã mở & lưu đề chia sẻ "${decodedExam.title}"!`, 'success');
          return;
        }
      } catch (err) {
        showToast('Mã di động không hợp lệ hoặc bị cắt thiếu ký tự.', 'error');
        return;
      }
    }

    // 2. Tìm trong Kho Đề cục bộ hoặc bộ nhớ đệm mã vừa chia sẻ trong phiên
    const localFound =
      exams.find((item) => item.id === code || item.id === `shared-${code}`) ||
      localSharedExams[code];
    if (localFound) {
      setShareCodeInput('');
      openSingleExamConfig(localFound);
      showToast(`Đã mở đề "${localFound.title}"!`, 'success');
      return;
    }

    // 3. Tải từ Firebase Firestore nếu đang trực tuyến
    if (!isFirebaseConfigured || !db || !user) {
      showToast('Không tìm thấy đề thi ứng với mã này.', 'error');
      return;
    }

    setIsLoadingShareCode(true);
    try {
      const snap = await getDoc(doc(db, 'artifacts', appId, 'public', 'data', 'shared_exams', code));
      if (snap.exists()) {
        const data = snap.data();
        const loadedExam = {
          id: `shared-${snap.id}`,
          title: data.title || 'Đề thi được chia sẻ',
          subject: data.subject || 'Tổng hợp',
          createdAt: Date.now(),
          questions: Array.isArray(data.questions) ? data.questions : [],
        };
        setExams((prev) => (prev.some((item) => item.id === loadedExam.id) ? prev : [loadedExam, ...prev]));
        setShareCodeInput('');
        openSingleExamConfig(loadedExam);
        showToast(`Đã tải đề "${loadedExam.title}" từ đám mây!`, 'success');
      } else {
        showToast('Không tìm thấy đề thi ứng với mã này.', 'error');
      }
    } catch (err) {
      showToast('Không thể tải đề từ mã chia sẻ lúc này.', 'error');
    } finally {
      setIsLoadingShareCode(false);
    }
  };

  const saveEditExam = async () => {
    if (userRole !== 'owner') {
      showToast('Chỉ tài khoản Chủ mới được sửa đề thi.', 'error');
      return;
    }
    if (!editExamModal || !editExamModal.title.trim()) return;
    const newTitle = editExamModal.title.trim();
    const newSubject = editExamModal.subject.trim() || 'Chung';

    setExams((prev) =>
      prev.map((e) =>
        e.id === editExamModal.id ? { ...e, title: newTitle, subject: newSubject } : e
      )
    );

    if (isFirebaseConfigured && db && user) {
      try {
        await updateDoc(
          doc(db, 'artifacts', appId, 'public', 'data', 'public_exams', editExamModal.id),
          {
            title: newTitle,
            subject: newSubject,
            updatedBy: currentUsername,
            updatedAtMs: Date.now(),
            updatedAt: serverTimestamp(),
          }
        );
        showToast('Đã cập nhật đề thi & đồng bộ tới tất cả tài khoản Khách!', 'success');
      } catch (e) {
        const target = exams.find((x) => x.id === editExamModal.id);
        if (target) {
          await setDoc(
            doc(db, 'artifacts', appId, 'public', 'data', 'public_exams', editExamModal.id),
            {
              ...target,
              title: newTitle,
              subject: newSubject,
              ownerUsername: target.ownerUsername || currentUsername,
              updatedBy: currentUsername,
              updatedAtMs: Date.now(),
              updatedAt: serverTimestamp(),
            }
          ).catch(() => {});
        }
        showToast('Đã cập nhật thông tin đề thi!', 'success');
      }
    } else {
      try {
        const saved = JSON.parse(localStorage.getItem('quizmaster_portable_exams') || '[]');
        const idx = saved.findIndex((x) => x.id === editExamModal.id);
        if (idx >= 0) {
          saved[idx] = { ...saved[idx], title: newTitle, subject: newSubject };
          localStorage.setItem('quizmaster_portable_exams', JSON.stringify(saved));
        }
      } catch (e) {}
      showToast('Đã cập nhật thông tin đề thi cục bộ!', 'success');
    }
    setEditExamModal(null);
  };

  const saveEditedQuestion = async () => {
    if (!editQuestionModal) return;
    if (!editQuestionModal.question.trim()) {
      showToast('Nội dung câu hỏi không được để trống!', 'error');
      return;
    }
    const cleanLevel = ['nb', 'th', 'vd'].includes(editQuestionModal.level)
      ? editQuestionModal.level
      : null;
    const updatedFields = {
      question: editQuestionModal.question.trim(),
      options: editQuestionModal.options.map((o) => String(o || '').trim()),
      correctIndex: Math.max(0, Math.min(3, Number(editQuestionModal.correctIndex) || 0)),
      level: cleanLevel,
      levelClassified: Boolean(cleanLevel),
      explanation: String(editQuestionModal.explanation || '').trim(),
      unitLabel: editQuestionModal.unitLabel.trim() || null,
      chapter: editQuestionModal.unitLabel.trim() || null,
    };

    if (editQuestionModal.source === 'draft') {
      setDraftQuestions((prev) =>
        prev.map((q, idx) => (idx === editQuestionModal.index ? { ...q, ...updatedFields } : q))
      );
      showToast('Đã cập nhật câu hỏi trong bản nháp!', 'success');
      setEditQuestionModal(null);
      return;
    }

    if (userRole !== 'owner') {
      showToast('Chỉ tài khoản Chủ mới được sửa câu hỏi trong Kho Đề.', 'error');
      return;
    }
    const targetExam = exams.find((e) => e.id === editQuestionModal.examId);
    if (!targetExam) return;
    const nextQuestions = targetExam.questions.map((q, idx) =>
      idx === editQuestionModal.index ? { ...q, ...updatedFields } : q
    );
    const updatedExam = {
      ...targetExam,
      unitSummary: buildUnitSummary(nextQuestions),
      questions: nextQuestions,
    };
    setExams((prev) => prev.map((e) => (e.id === targetExam.id ? updatedExam : e)));
    setPreviewExam((prev) => (prev && prev.id === targetExam.id ? updatedExam : prev));

    if (isFirebaseConfigured && db && user) {
      try {
        await updateDoc(doc(db, 'artifacts', appId, 'public', 'data', 'public_exams', targetExam.id), {
          questions: nextQuestions,
          unitSummary: updatedExam.unitSummary,
          updatedBy: currentUsername,
          updatedAtMs: Date.now(),
          updatedAt: serverTimestamp(),
        });
        showToast('Đã lưu câu hỏi & đồng bộ lên Firestore!', 'success');
      } catch (e) {
        showToast('Đã cập nhật câu hỏi cục bộ (chưa đồng bộ được đám mây).', 'info');
      }
    } else {
      try {
        const saved = JSON.parse(localStorage.getItem('quizmaster_portable_exams') || '[]');
        const nextSaved = [updatedExam, ...saved.filter((x) => x.id !== updatedExam.id)].slice(0, 50);
        localStorage.setItem('quizmaster_portable_exams', JSON.stringify(nextSaved));
      } catch (e) {}
      showToast('Đã cập nhật câu hỏi cục bộ!', 'success');
    }
    setEditQuestionModal(null);
  };

const handleClearHistory = () => {
  if (userRole !== 'owner') {
    showToast('Chỉ tài khoản Chủ mới được xóa lịch sử làm bài.', 'error');
    return;
  }
  setHistory([]);
  try {
    localStorage.removeItem('quizmaster_history');
  } catch (e) {}
  showToast('Đã xóa lịch sử làm bài gần đây.', 'info');
};  
const confirmDeleteExam = async () => {
    if (userRole !== 'owner') {
      showToast('Chỉ tài khoản Chủ mới được xóa đề thi.', 'error');
      setDeleteExamModal(null);
      return;
    }
    if (!deleteExamModal) return;
    const idToDelete = deleteExamModal.id;
    setExams((prev) => prev.filter((e) => e.id !== idToDelete));
    setSelectedExamIds((prev) => prev.filter((id) => id !== idToDelete));
    try {
      const saved = JSON.parse(localStorage.getItem('quizmaster_portable_exams') || '[]');
      localStorage.setItem(
        'quizmaster_portable_exams',
        JSON.stringify(saved.filter((e) => e.id !== idToDelete))
      );
    } catch (e) {}
    setDeleteExamModal(null);

    if (userRole === 'owner' && isFirebaseConfigured && db && user) {
      try {
        await deleteDoc(doc(db, 'artifacts', appId, 'public', 'data', 'public_exams', idToDelete));
        showToast('Đã xóa đề thi khỏi kho chung trên Firestore!', 'info');
      } catch (e) {
        showToast('Đã xóa đề thi khỏi kho đề.', 'info');
      }
    } else {
      showToast('Đã xóa đề thi khỏi kho đề.', 'info');
    }
  };

  // ==========================================
  // BẮT ĐẦU LÀM BÀI (THEO CẤU HÌNH)
  // ==========================================
  const startQuiz = () => {
    if (!configModal) return;
   let pool =
  selectedUnits.length > 0
    ? configModal.questions.filter((q) => selectedUnits.includes(normalizeUnitLabel(q)))
    : [...configModal.questions];
if (pool.length === 0) pool = [...configModal.questions];

    // Sắp xếp / trộn theo lựa chọn
    if (quizConfig.order === 'random') {
      pool = shuffleArray(pool).map((q) => {
        const indexed = q.options.map((text, idx) => ({ text, isCorrect: idx === q.correctIndex }));
        const shuffledOpts = shuffleArray(indexed);
        return {
          ...q,
          options: shuffledOpts.map((o) => o.text),
          correctIndex: shuffledOpts.findIndex((o) => o.isCorrect),
        };
      });
    } else if (quizConfig.order === 'level') {
      const nb = shuffleArray(pool.filter((q) => q.level === 'nb'));
      const th = shuffleArray(pool.filter((q) => q.level === 'th'));
      const vd = shuffleArray(pool.filter((q) => q.level === 'vd'));
      const other = shuffleArray(pool.filter((q) => !['nb', 'th', 'vd'].includes(q.level)));
      pool = [...nb, ...th, ...vd, ...other];
    }

    // Giới hạn số lượng câu hỏi
    if (quizConfig.count !== 'all') {
      const target = Math.min(Number(quizConfig.count) || pool.length, pool.length);
      if (quizConfig.order === 'level') {
        const nbCount = Math.round(target * 0.4);
        const thCount = Math.round(target * 0.4);
        const vdCount = Math.max(0, target - nbCount - thCount);
        const nb = pool.filter((q) => q.level === 'nb').slice(0, nbCount);
        const th = pool.filter((q) => q.level === 'th').slice(0, thCount);
        const vd = pool.filter((q) => q.level === 'vd').slice(0, vdCount);
        const picked = [...nb, ...th, ...vd];
        const pickedIds = new Set(picked.map((q) => q.id));
        const remaining = pool.filter((q) => !pickedIds.has(q.id));
        pool = [...picked, ...remaining].slice(0, target);
      } else {
        pool = pool.slice(0, target);
      }
    }

    setActiveQuiz({
      title: configModal.title,
      mode: quizConfig.mode,
      useAI: quizConfig.useAI,
      questions: pool,
      answers: {},
      currentIndex: 0,
      elapsedSeconds: 0,
      submitted: false,
      savedToLB: false,
    });
    setConfigModal(null);
    setActiveTab('lam-bai');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  // ==========================================
  // XỬ LÝ LÀM BÀI & GIẢI THÍCH AI
  // ==========================================
  const handleSelectOption = (qIndex, optIndex) => {
    if (!activeQuiz || activeQuiz.submitted) return;
    if (activeQuiz.mode === 'practice' && activeQuiz.answers[qIndex] !== undefined) return;
    setActiveQuiz((prev) => ({
      ...prev,
      answers: { ...prev.answers, [qIndex]: optIndex },
    }));
  };

  const handleRequestAIExplain = async (q) => {
    if (aiExplanations[q.id] || loadingAIExplain === q.id) return;
    setLoadingAIExplain(q.id);
    try {
      const text = await explainQuestionWithGemini(q);
      setAiExplanations((prev) => ({ ...prev, [q.id]: text }));
    } catch (e) {
      setAiExplanations((prev) => ({
        ...prev,
        [q.id]: q.explanation || 'Hiện chưa thể kết nối Gemini API. Vui lòng thử lại sau.',
      }));
      showToast('Không thể gọi Gemini API, hiển thị giải thích mặc định.', 'error');
    } finally {
      setLoadingAIExplain(null);
    }
  };

  const submitQuiz = () => {
    if (!activeQuiz || activeQuiz.submitted) return;
    const { correct, total, score } = computeQuizScore(activeQuiz);

    setActiveQuiz((prev) => ({ ...prev, submitted: true }));
    setHistory((prev) => [
      {
        id: `hist-${Date.now()}`,
        title: activeQuiz.title,
        score,
        correct,
        total,
        timeSeconds: activeQuiz.elapsedSeconds,
        mode: activeQuiz.mode,
        date: new Date().toLocaleString('vi-VN'),
      },
      ...prev,
    ]);
    showToast(`Hoàn thành! Bạn đạt ${score}/10 điểm (${correct}/${total} câu đúng).`, 'success');
  };
const retryWrongQuestions = () => {
  if (!activeQuiz || !activeQuiz.submitted) return;
  const wrongPool = activeQuiz.questions.filter(
    (q, idx) => activeQuiz.answers[idx] !== q.correctIndex
  );
  if (wrongPool.length === 0) {
    showToast('Bạn đã làm đúng 100% câu, không có câu sai để làm lại!', 'success');
    return;
  }
  setActiveQuiz({
    title: `${activeQuiz.title} (Làm lại câu sai)`,
    mode: 'practice',
    useAI: activeQuiz.useAI,
    questions: wrongPool,
    answers: {},
    currentIndex: 0,
    elapsedSeconds: 0,
    submitted: false,
    savedToLB: false,
  });
  window.scrollTo({ top: 0, behavior: 'smooth' });
};
  const saveScoreToLeaderboard = async () => {
    if (!activeQuiz || !activeQuiz.submitted || activeQuiz.savedToLB) return;
    const { correct, total, score } = computeQuizScore(activeQuiz);
    const entry = {
      name: playerName.trim() || 'Thí sinh ẩn danh',
      score,
      correct,
      total,
      examTitle: activeQuiz.title,
      timeSeconds: activeQuiz.elapsedSeconds,
      createdAt: Date.now(),
    };

    if (isFirebaseConfigured && db && user) {
      try {
        await addDoc(collection(db, 'artifacts', appId, 'public', 'data', 'leaderboard'), {
          ...entry,
          timestamp: serverTimestamp(),
          userId: user.uid,
        });
        showToast('Đã lưu điểm lên Bảng xếp hạng trực tuyến!', 'success');
      } catch (e) {
        setLeaderboard((prev) =>
          sortLeaderboard([{ id: `local-${Date.now()}`, ...entry }, ...prev])
        );
        showToast('Đã lưu điểm vào Bảng xếp hạng cục bộ.', 'info');
      }
    } else {
      setLeaderboard((prev) =>
        sortLeaderboard([{ id: `local-${Date.now()}`, ...entry }, ...prev])
      );
      showToast('Đã lưu điểm vào Bảng xếp hạng cục bộ!', 'success');
    }
    setActiveQuiz((prev) => ({ ...prev, savedToLB: true }));
  };

  // ==========================================
  // NHẬP ĐỀ & TẠO CÂU HỎI BẰNG AI
  // ==========================================
  const handleGenerateAI = async () => {
  if (!aiForm.topic.trim()) {
    showToast('Vui lòng nhập chủ đề cần tạo câu hỏi!', 'error');
    return;
  }
  const safeCount = Math.max(1, Math.min(100, Number(aiForm.count) || 10));
  setIsGeneratingAI(true);
  try {
    const generated = await generateQuestionsWithGemini({
      ...aiForm,
      count: safeCount,
      fillIfShort: aiFillIfShort,
    });
    setImportTitle(aiForm.title || `Đề AI: ${aiForm.topic}`);
    setImportSubject(aiForm.subject || 'Tổng hợp');
    setDraftQuestions(generated);

    if (!aiFillIfShort && generated.length < safeCount) {
      showToast(
        `Chủ đề ngắn nên chỉ tạo được ${generated.length}/${safeCount} câu (chế độ không bổ sung).`,
        'info'
      );
    } else {
      showToast(`Đã tạo thành công ${generated.length} câu hỏi bằng Gemini AI!`, 'success');
    }
  } catch (err) {
    showToast('Không thể gọi Gemini API lúc này. Hãy thử lại hoặc kiểm tra kết nối.', 'error');
  } finally {
    setIsGeneratingAI(false);
  }
};

const persistLocalExam = (exam) => {
  try {
    const saved = JSON.parse(localStorage.getItem('quizmaster_portable_exams') || '[]');
    const updated = [exam, ...saved.filter((x) => x.id !== exam.id)].slice(0, 50);
    localStorage.setItem('quizmaster_portable_exams', JSON.stringify(updated));
  } catch (e) {}
};

const saveDraftExam = async (customQuestions = null, forceSave = false) => {
  if (userRole !== 'owner') {
    showToast('Chỉ tài khoản Chủ mới được lưu đề thi.', 'error');
    return;
  }
  const listToSave = Array.isArray(customQuestions) ? customQuestions : draftQuestions;
  if (listToSave.length === 0) return;

  const existingMap = new Map();
  exams.forEach((ex) => {
    (ex.questions || []).forEach((q) => {
      const key = normalizeQuestionKey(q.question);
      if (key && !existingMap.has(key)) {
        existingMap.set(key, { title: ex.title, subject: ex.subject });
      }
    });
  });

  const matches = [];
  listToSave.forEach((q, draftIdx) => {
    const hit = existingMap.get(normalizeQuestionKey(q.question));
    if (hit) {
      matches.push({
        draftIdx,
        existingExamTitle: hit.title,
        existingSubject: hit.subject,
      });
    }
  });

  if (matches.length > 0 && !forceSave) {
    setDuplicateModal({ matches, pendingQuestions: listToSave });
    return;
  }

 const newId = `exam-${Date.now()}`;
    const newExam = {
      id: newId,
      title: importTitle.trim() || `Đề mới (${new Date().toLocaleDateString('vi-VN')})`,
      subject: importSubject.trim() || 'Tổng hợp',
      createdAt: Date.now(),
      sourceType: importMode === 'lecture' ? 'lecture' : importMode,
      unitMode: detectExamUnitMode(listToSave, lectureStructureHint),
      unitSummary: buildUnitSummary(listToSave),
      questions: listToSave,
    };
  setExams((prev) => [newExam, ...prev]);

    if (userRole === 'owner' && isFirebaseConfigured && db && user) {
      try {
        await setDoc(doc(db, 'artifacts', appId, 'public', 'data', 'public_exams', newId), {
  ...newExam,
  ownerUid: user.uid,
  ownerUsername: currentUsername,
  updatedBy: currentUsername,
  updatedAt: serverTimestamp(),
});
        showToast(`Đã lưu & đồng bộ đề "${newExam.title}" cho tất cả người dùng!`, 'success');
      } catch (e) {
        persistLocalExam({ ...newExam, id: `portable-${newExam.id}` });
        showToast(`Đã lưu đề "${newExam.title}" vào bộ nhớ máy (chưa đồng bộ được đám mây).`, 'info');
      }
    } else {
      persistLocalExam(newExam);
      showToast(`Đã lưu đề "${newExam.title}" vào Kho Đề (đã lưu localStorage)!`, 'success');
    }

    setDraftQuestions([]);
    setRawText('');
    setActiveTab('kho-de');
  };
const handleGenerateFromLecture = async () => {
  if (!lectureFile && !lectureNotes.trim()) {
    showToast('Hãy chọn file slide (.pptx/.pdf/ảnh) hoặc dán nội dung bài giảng!', 'error');
    return;
  }
  if (lectureFile && lectureFile.name.toLowerCase().endsWith('.ppt')) {
    showToast('File .ppt cũ chưa hỗ trợ trực tiếp. Hãy xuất sang .pptx, .pdf hoặc ảnh slide.', 'error');
    return;
  }
  if (lectureFile && lectureFile.size > 15 * 1024 * 1024) {
    showToast('File khá lớn (>15MB), nên chia nhỏ theo từng chương/lô trang để tránh lỗi.', 'info');
  }

  const requestedCount = Math.max(1, Math.min(100, Number(lectureCount) || 10));
  setIsGeneratingLecture(true);
  try {
    const { questions: generated, truncated } = await generateQuestionsFromLecture({
      title: lectureTitle,
      subject: lectureSubject,
      count: requestedCount,
      scope: lectureScope,
      structureHint: lectureStructureHint,
      file: lectureFile,
      extraText: lectureNotes,
      fillWithAI: lectureFillWithAI,
    });
    setIsTruncatedWarning(Boolean(truncated));

    if (generated.length === 0) {
      showToast('Chưa trích xuất được câu hỏi từ bài giảng.', 'info');
      return;
    }

    setImportTitle(
      lectureTitle.trim() ||
        (lectureFile ? lectureFile.name.replace(/\.[^.]+$/, '') : 'Đề ôn tập bài giảng')
    );
    setImportSubject(lectureSubject.trim() || 'Tổng hợp');
    setDraftQuestions(generated);

    if (truncated) {
      showToast(
        `Đã tạo ${generated.length} câu. Lưu ý: tài liệu quá dài nên AI chỉ đọc 35.000 ký tự đầu tiên.`,
        'info'
      );
    } else if (!lectureFillWithAI && generated.length < requestedCount) {
      showToast(
        `Tài liệu ngắn nên chỉ trích xuất được ${generated.length}/${requestedCount} câu (chế độ không bổ sung).`,
        'info'
      );
    } else {
      showToast(`Đã tạo ${generated.length} câu hỏi từ bài giảng!`, 'success');
    }
  } catch (err) {
    showToast(err?.message || 'Không thể trích xuất bài giảng lúc này.', 'error');
  } finally {
    setIsGeneratingLecture(false);
  }
};  // Đóng modal bằng phím Escape
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key !== 'Escape') return;
      if (editQuestionModal) setEditQuestionModal(null);
      else if (resetPassModal) setResetPassModal(null);
      else if (shareModal) setShareModal(null);
      else if (duplicateModal) setDuplicateModal(null);
      else if (confirmQuizAction) setConfirmQuizAction(null);
      else if (deleteExamModal) setDeleteExamModal(null);
      else if (editExamModal) setEditExamModal(null);
      else if (previewExam) setPreviewExam(null);
      else if (configModal) setConfigModal(null);
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [
    editQuestionModal,
    resetPassModal,
    shareModal,
    duplicateModal,
    confirmQuizAction,
    deleteExamModal,
    editExamModal,
    previewExam,
    configModal,
  ]);

  // Thống kê nhanh
  const stats = useMemo(() => {
    const attempts = history.length;
    const avgScore = attempts > 0 ? (history.reduce((s, h) => s + h.score, 0) / attempts).toFixed(2) : '0.00';
    const bestScore = attempts > 0 ? Math.max(...history.map((h) => h.score)).toFixed(2) : '0.00';
    const totalAnswered = history.reduce((s, h) => s + h.total, 0);
    return { attempts, avgScore, bestScore, totalAnswered };
  }, [history]);

  // ==========================================
  // RENDER GIAO DIỆN
  // ==========================================
 const navTabs = [
  { id: 'kho-de', label: 'Kho Đề', icon: BookOpen },
  ...(userRole === 'owner' ? [{ id: 'nhap-de', label: 'Nhập Đề', icon: FileUp }] : []),
  ...(userRole === 'owner' ? [{ id: 'quan-ly-khach', label: 'Khách', icon: User }] : []),
  { id: 'lam-bai', label: 'Làm Bài', icon: PenTool },
  ...(!activeQuiz || activeQuiz.submitted
    ? [{ id: 'thong-ke', label: 'Thống Kê', icon: BarChart3 }]
    : []),
];

  // Màn hình đăng nhập Chủ / Khách
  if (!userRole) {
    return (
      <div>
        <div className="min-h-screen bg-slate-100 text-slate-900 dark:bg-slate-950 dark:text-slate-100 flex items-center justify-center p-4 transition-colors duration-200">
          <div className="w-full max-w-md rounded-3xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-2xl p-6 sm:p-8 space-y-6">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-3">
                <div className="w-11 h-11 rounded-2xl bg-gradient-to-br from-indigo-600 to-violet-600 flex items-center justify-center text-white shadow-lg">
                  <Sparkles className="w-6 h-6" />
                </div>
                <div>
                  <h1 className="font-extrabold text-xl leading-tight">QuizMaster AI</h1>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Đăng nhập để truy cập hệ thống
                  </p>
                </div>
              </div>
              <button
                onClick={() => setDarkMode((d) => !d)}
                className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-amber-300"
                title="Đổi giao diện Sáng/Tối"
              >
                {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
              </button>
            </div>

            <form onSubmit={handleUnifiedLogin} className="space-y-4">
              <div>
                <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1.5">
                  Tên tài khoản (hoặc Email)
                </label>
                <div className="relative">
                  <User className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={loginUsername}
                    onChange={(e) => setLoginUsername(e.target.value)}
                    placeholder="Nhập tên tài khoản..."
                    className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1.5">
                  Mật khẩu
                </label>
                <div className="relative">
                  <Lock className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="password"
                    value={loginPassword}
                    onChange={(e) => setLoginPassword(e.target.value)}
                    placeholder="Nhập mật khẩu..."
                    className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                  />
                </div>
              </div>

              {loginError && (
                <p className="text-xs font-semibold text-rose-600 dark:text-rose-400 flex items-center gap-1.5">
                  <AlertCircle className="w-4 h-4 shrink-0" /> {loginError}
                </p>
              )}

              <button
                type="submit"
                disabled={isLoggingIn}
                className="w-full py-3 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:opacity-95 text-white font-bold text-sm shadow flex items-center justify-center gap-2 transition disabled:opacity-50"
              >
                {isLoggingIn ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <ShieldCheck className="w-4 h-4" />
                )}
                Đăng nhập vào QuizMaster AI
              </button>
            </form>
          </div>
        </div>
      </div>
    );
  }

return (
    <div>
      <div className="min-h-screen bg-slate-100 text-slate-900 dark:bg-slate-950 dark:text-slate-100 transition-colors duration-200 flex flex-col">
        {/* ==================== HEADER GỌN GÀNG ==================== */}
        <header className="sticky top-0 z-40 border-b border-slate-200 dark:border-slate-800 bg-white/95 dark:bg-slate-900/95 backdrop-blur">
          <div className="max-w-6xl mx-auto px-3 sm:px-4 h-14 flex items-center justify-between gap-2">
            {/* Logo & trạng thái */}
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-600 to-violet-600 flex items-center justify-center text-white shrink-0 shadow">
                <Sparkles className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <h1 className="font-bold text-sm sm:text-base leading-tight truncate">
                  QuizMaster AI
                </h1>
                <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                  <span className="inline-flex items-center gap-1">
                    {isFirebaseConfigured && isOnline ? (
                      <>
                        <Wifi className="w-3 h-3 text-emerald-500" />
                        <span className="text-emerald-600 dark:text-emerald-400 font-medium">Online</span>
                      </>
                    ) : (
                      <>
                        <WifiOff className="w-3 h-3 text-amber-500" />
                        <span className="text-amber-600 dark:text-amber-400 font-medium">Cục bộ</span>
                      </>
                    )}
                  </span>
                  <span className="hidden sm:inline">•</span>
                  <span className="hidden sm:inline font-mono">
                    {clock.toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                  </span>
                </div>
              </div>
            </div>

            {/* Huy hiệu vai trò + thời gian làm bài + nút Sáng/Tối + Đăng xuất */}
            <div className="flex items-center gap-2">
              <span
                className={`hidden sm:inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-bold border ${
                  userRole === 'owner'
                    ? 'bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border-indigo-500/30'
                    : 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                }`}
              >
                {userRole === 'owner' ? (
                  <>
                    <ShieldCheck className="w-3.5 h-3.5" /> Chủ{currentUsername ? ` • ${currentUsername}` : ''}
                  </>
                ) : (
                  <>
                    <User className="w-3.5 h-3.5" /> {currentUsername || 'Khách'}
                  </>
                )}
              </span>
              {activeQuiz && !activeQuiz.submitted && (
                <button
                  onClick={() => setActiveTab('lam-bai')}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-indigo-600 text-white text-xs font-semibold font-mono shadow-sm hover:bg-indigo-500 transition"
                >
                  <Clock className="w-3.5 h-3.5" />
                  <span>{formatTimer(activeQuiz.elapsedSeconds)}</span>
                </button>
              )}
              <button
                onClick={() => setDarkMode((d) => !d)}
                className="p-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-amber-300 hover:bg-slate-100 dark:hover:bg-slate-700 transition"
                title={darkMode ? 'Chuyển sang chế độ Sáng' : 'Chuyển sang chế độ Tối'}
                aria-label="Chuyển giao diện Sáng/Tối"
              >
                {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
              </button>
              <button
                onClick={handleLogoutRole}
                className="p-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40 dark:hover:text-rose-400 transition"
                title="Đăng xuất / Đổi tài khoản"
                aria-label="Đăng xuất / Đổi tài khoản"
              >
                <LogOut className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* 4 Tab điều hướng — ẩn hoàn toàn khi đang làm bài chưa nộp */}
          {(!activeQuiz || activeQuiz.submitted) && (
            <nav className="max-w-6xl mx-auto px-2 sm:px-4 flex border-t border-slate-100 dark:border-slate-800/80">
              {navTabs.map((tab) => {
                const Icon = tab.icon;
                const isActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id)}
                    className={`flex-1 flex items-center justify-center gap-1.5 py-2.5 text-xs sm:text-sm font-semibold border-b-2 transition ${
                      isActive
                        ? 'border-indigo-600 text-indigo-600 dark:border-indigo-400 dark:text-indigo-300 bg-indigo-50/50 dark:bg-indigo-950/30'
                        : 'border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>
          )}
        </header>

        {/* ==================== NỘI DUNG CHÍNH ==================== */}
        <main className="flex-1 max-w-6xl w-full mx-auto px-3 sm:px-4 py-5 pb-24">
          {/* ---------- TAB 1: KHO ĐỀ THI ---------- */}
          {activeTab === 'kho-de' && (
            <div className="space-y-5">
              {/* Thanh tìm kiếm thông minh & lọc môn */}
              <section className="p-4 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-3">
                <div className="flex flex-col sm:flex-row gap-3">
                  <div className="relative flex-1">
                    <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="Tìm theo tên đề, môn học, nội dung câu hỏi hoặc đáp án..."
                      className="w-full pl-9 pr-9 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    />
                    {searchQuery && (
                      <button
                        onClick={() => setSearchQuery('')}
                        className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 rounded-full text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-800 dark:text-slate-300"
                        title="Xóa tìm kiếm"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    )}
                  </div>

                  <select
                    value={subjectFilter}
                    onChange={(e) => setSubjectFilter(e.target.value)}
                    className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm font-medium focus:outline-none focus:ring-2 focus:ring-indigo-500"
                  >
                    {allSubjects.map((sub) => (
                      <option key={sub} value={sub}>
                        {sub}
                      </option>
                    ))}
                  </select>
                </div>

                {/* Thanh công cụ Trộn nhiều đề thi */}
                <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-100 dark:border-slate-800">
                  <div className="flex items-center gap-2 flex-wrap">
                    <button
                      onClick={selectAllFiltered}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-700 transition"
                    >
                      <CheckSquare className="w-3.5 h-3.5" /> Chọn hết
                    </button>
                    <button
                      onClick={deselectAll}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-700 transition"
                    >
                      <Square className="w-3.5 h-3.5" /> Bỏ chọn
                    </button>
                    <span className="text-xs text-slate-500 dark:text-slate-400">
                      Đã chọn: <strong className="text-indigo-600 dark:text-indigo-400">{selectedExamIds.length}</strong> đề ({totalSelectedQuestions} câu)
                    </span>
                  </div>

                  <button
                    onClick={openMixExamConfig}
                    disabled={selectedExamIds.length === 0}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs sm:text-sm font-semibold bg-gradient-to-r from-indigo-600 to-violet-600 text-white shadow hover:opacity-95 disabled:opacity-40 disabled:cursor-not-allowed transition"
                  >
                    <Shuffle className="w-4 h-4" /> Trộn đề & Tiếp tục
                  </button>
                </div>

                {/* Ô mở đề nhanh bằng Mã chia sẻ (QM2 / QM1 / ID Firestore) */}
                <form
                  onSubmit={handleOpenByShareCode}
                  className="flex flex-col sm:flex-row gap-2 pt-2 border-t border-slate-100 dark:border-slate-800"
                >
                  <div className="relative flex-1">
                    <Link2 className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={shareCodeInput}
                      onChange={(e) => setShareCodeInput(e.target.value)}
                      placeholder="Dán mã chia sẻ (QM2:..., QM1:..., hoặc mã đề Firestore) để mở nhanh..."
                      className="w-full pl-9 pr-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs sm:text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={isLoadingShareCode}
                    className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-slate-900 dark:bg-slate-700 hover:opacity-90 text-white text-xs sm:text-sm font-semibold disabled:opacity-50 transition"
                  >
                    {isLoadingShareCode ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <Share2 className="w-4 h-4" />
                    )}
                    Mở bằng mã
                  </button>
                </form>
              </section>

              {/* Danh sách câu hỏi khớp từ khóa tìm kiếm */}
              {searchQuery.trim() && (
                <section className="p-4 rounded-2xl bg-indigo-50/70 dark:bg-slate-900 border border-indigo-200 dark:border-indigo-900/70 space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-bold text-indigo-900 dark:text-indigo-300 flex items-center gap-2">
                      <Search className="w-4 h-4" /> Câu hỏi khớp từ khóa ({matchedQuestions.length})
                    </h2>
                  </div>
                  {matchedQuestions.length === 0 ? (
                    <p className="text-sm text-slate-600 dark:text-slate-400">
                     Không tìm thấy câu hỏi nào khớp với &ldquo;{searchQuery}&rdquo;.
                    </p>
                  ) : (
                    <div className="grid gap-2.5">
                      {matchedQuestions.map((mq) => (
                        <div
                          key={`${mq.examTitle}-${mq.id}`}
                          className="p-3 rounded-xl bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-sm"
                        >
                          <div className="flex items-center gap-2 mb-1 text-xs">
                            <span className="px-2 py-0.5 rounded-full bg-indigo-100 dark:bg-indigo-900/50 text-indigo-700 dark:text-indigo-300 font-semibold">
                              {mq.subject}
                            </span>
                            <span className="text-slate-500 dark:text-slate-400 truncate">{mq.examTitle}</span>
                          </div>
                          <p className="font-medium text-slate-900 dark:text-slate-100 mb-1.5">
                            <HighlightText text={mq.question} query={searchQuery} />
                          </p>
                          <div className="grid sm:grid-cols-2 gap-1 text-xs text-slate-600 dark:text-slate-300">
                            {mq.options.map((opt, idx) => (
                              <div
                                key={idx}
                                className={
                                  idx === mq.correctIndex
                                    ? 'text-emerald-700 dark:text-emerald-400 font-semibold'
                                    : ''
                                }
                              >
                                {LETTERS[idx]}. <HighlightText text={opt} query={searchQuery} />
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              )}

              {/* Lưới thẻ đề thi */}
              {filteredExams.length === 0 ? (
                <div className="p-10 text-center rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
                  <BookOpen className="w-10 h-10 mx-auto text-slate-400 mb-2" />
                  <p className="font-semibold text-slate-700 dark:text-slate-200">
                    Không tìm thấy đề thi phù hợp
                  </p>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                    Thử đổi bộ lọc môn học hoặc sang tab Nhập Đề để tạo đề mới bằng AI.
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {filteredExams.map((exam) => {
                    const isSelected = selectedExamIds.includes(exam.id);
                    return (
                      <article
                        key={exam.id}
                        className={`p-4 rounded-2xl bg-white dark:bg-slate-900 border transition shadow-sm flex flex-col justify-between gap-4 ${
                          isSelected
                            ? 'border-indigo-500 ring-2 ring-indigo-500/20'
                            : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-start gap-3">
                          <button
                            onClick={() => toggleSelectExam(exam.id)}
                            className="mt-0.5 text-indigo-600 dark:text-indigo-400 shrink-0"
                            title="Chọn đề để trộn"
                          >
                            {isSelected ? (
                              <CheckSquare className="w-5 h-5" />
                            ) : (
                              <Square className="w-5 h-5 text-slate-400" />
                            )}
                          </button>

                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-2 flex-wrap mb-1">
                              <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300">
                                <HighlightText text={exam.subject} query={searchQuery} />
                              </span>
                              <span className="text-xs text-slate-500 dark:text-slate-400 flex items-center gap-1">
                                <Layers className="w-3.5 h-3.5" /> {exam.questions.length} câu
                              </span>
                            </div>
                            <h3 className="font-bold text-base text-slate-900 dark:text-slate-100 leading-snug">
                              <HighlightText text={exam.title} query={searchQuery} />
                            </h3>
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100 dark:border-slate-800">
                          <button
                            onClick={() => openSingleExamConfig(exam)}
                            className="flex-1 min-w-[100px] inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold transition"
                          >
                            <Play className="w-3.5 h-3.5" /> Làm bài
                          </button>
                          <button
                            type="button"
                            onClick={() => setPreviewExam(exam)}
                            className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
                            title="Xem trước nội dung đề"
                          >
                            <Eye className="w-4 h-4" />
                          </button>
                          <button
                            type="button"
                            onClick={() => handleShareExam(exam)}
                            className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 text-indigo-600 dark:text-indigo-400 hover:bg-indigo-50 dark:hover:bg-indigo-950/40 transition"
                            title="Chia sẻ đề thi (link / mã QM2)"
                          >
                            <Share2 className="w-4 h-4" />
                          </button>
                          {userRole === 'owner' && (
                            <>
                              <button
                                type="button"
                                onClick={() =>
                                  setEditExamModal({ id: exam.id, title: exam.title, subject: exam.subject })
                                }
                                className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
                                title="Đổi tên / môn học"
                              >
                                <Edit3 className="w-4 h-4" />
                              </button>
                              <button
                                type="button"
                                onClick={() => setDeleteExamModal(exam)}
                                className="p-2 rounded-xl border border-rose-200 dark:border-rose-900/60 text-rose-600 dark:text-rose-400 hover:bg-rose-50 dark:hover:bg-rose-950/40 transition"
                                title="Xóa đề"
                              >
                                <Trash2 className="w-4 h-4" />
                              </button>
                            </>
                          )}
                        </div>
                      </article>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* ---------- TAB 2: NHẬP ĐỀ & AI ---------- */}
          {activeTab === 'nhap-de' && userRole === 'owner' && (
            <div className="space-y-5">
              {/* Chọn chế độ */}
              <div className="flex gap-2 p-1.5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 w-fit">
                <button
                  onClick={() => setImportMode('ai')}
                  className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-sm font-semibold transition ${
                    importMode === 'ai'
                      ? 'bg-indigo-600 text-white shadow'
                      : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                  }`}
                >
                  <Sparkles className="w-4 h-4" /> Tạo bằng Gemini AI
                </button>
                <button
                  onClick={() => setImportMode('text')}
                  className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-sm font-semibold transition ${
                    importMode === 'text'
                      ? 'bg-indigo-600 text-white shadow'
                      : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                  }`}
                >
                  <FileUp className="w-4 h-4" /> Nhập TXT / Dán văn bản
                </button>
<button
  type="button"
  onClick={() => setImportMode('lecture')}
  className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-sm font-semibold transition ${
    importMode === 'lecture'
      ? 'bg-indigo-600 text-white shadow'
      : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
  }`}
>
  <BookOpen className="w-4 h-4" /> Bài giảng (PPT)
</button>
              </div>

              {importMode === 'ai' && (
                <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-4">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-indigo-500" />
                    <h2 className="font-bold text-lg">Tạo đề trắc nghiệm tự động bằng Gemini AI</h2>
                  </div>

                  <div className="grid sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">
                        Tên bộ đề
                      </label>
                      <input
                        type="text"
                        value={aiForm.title}
                        onChange={(e) => setAiForm({ ...aiForm, title: e.target.value })}
                        className="w-full px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">
                        Môn học
                      </label>
                      <input
                        type="text"
                        value={aiForm.subject}
                        onChange={(e) => setAiForm({ ...aiForm, subject: e.target.value })}
                        className="w-full px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">
                      Chủ đề / Nội dung chi tiết
                    </label>
                    <input
                      type="text"
                      value={aiForm.topic}
                      onChange={(e) => setAiForm({ ...aiForm, topic: e.target.value })}
                      placeholder="VD: Hàm số mũ và Logarit, Chiến dịch Điện Biên Phủ..."
                      className="w-full px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                    />
                  </div>

                  <div className="grid sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">
                        Số lượng câu hỏi
                      </label>
                      <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        {[5, 10, 20, 40, 60, 100].map((n) => (
          <button
            key={n}
            type="button"
            onClick={() => setAiForm({ ...aiForm, count: n })}
            className={`px-3 py-2 rounded-xl text-xs font-bold border transition ${
              aiForm.count === n
                ? 'bg-indigo-600 text-white border-indigo-600'
                : 'bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
            }`}
          >
            {n} câu
          </button>
        ))}
        <input
          type="number"
          min={1}
          max={100}
          value={aiForm.count}
          onChange={(e) => {
            const raw = Number(e.target.value);
            if (Number.isNaN(raw)) return;
            setAiForm({ ...aiForm, count: Math.max(1, Math.min(100, raw)) });
          }}
          className="w-20 px-2.5 py-2 rounded-xl text-xs font-bold border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
          title="Nhập số lượng từ 1 đến 100"
        />
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setAiFillIfShort(false)}
          className={`px-3 py-1.5 rounded-xl text-xs font-semibold border transition ${
            !aiFillIfShort
              ? 'bg-emerald-600 text-white border-emerald-600'
              : 'bg-slate-50 dark:bg-slate-950 border-slate-300 dark:border-slate-700'
          }`}
        >
          Không bổ sung (tối đa số câu tạo được)
        </button>
        <button
          type="button"
          onClick={() => setAiFillIfShort(true)}
          className={`px-3 py-1.5 rounded-xl text-xs font-semibold border transition ${
            aiFillIfShort
              ? 'bg-amber-500 text-slate-950 border-amber-500'
              : 'bg-slate-50 dark:bg-slate-950 border-slate-300 dark:border-slate-700'
          }`}
        >
          Thiếu câu → AI bổ sung cho đủ
        </button>
      </div>
    </div>
                    </div>
                    <div>
                      <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">
                        Tỉ lệ mức độ
                      </label>
                      <input
                        type="text"
                        value={aiForm.difficultyNote}
                        onChange={(e) => setAiForm({ ...aiForm, difficultyNote: e.target.value })}
                        className="w-full px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>

                  <button
                    onClick={handleGenerateAI}
                    disabled={isGeneratingAI}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 text-white font-semibold text-sm shadow hover:opacity-95 disabled:opacity-50 transition"
                  >
                    {isGeneratingAI ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" /> Đang tạo câu hỏi bằng Gemini...
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-4 h-4" /> Tạo câu hỏi ngay
                      </>
                    )}
                  </button>
                </section>
              )}

              {importMode === 'text' && (
                <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="font-bold text-lg">Nhập đề từ PDF / Word (.docx) / TXT</h2>
                    <span className="text-[11px] px-2.5 py-1 rounded-full bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 font-semibold">
                      Tự nhận diện: In đậm • In nghiêng • Tô sáng • * • AI
                    </span>
                  </div>

                  {/* Vùng Kéo thả hoặc nhấn chọn file */}
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={handleDropFile}
                    onClick={() => !isParsingFile && fileInputRef.current?.click()}
                    className={`border-2 border-dashed rounded-2xl p-6 text-center cursor-pointer transition ${
                      isDragging
                        ? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-950/40 scale-[1.01]'
                        : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950/60 hover:border-indigo-400 dark:hover:border-indigo-500'
                    }`}
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".txt,.md,.pdf,.docx"
                      onChange={handleFileUpload}
                      className="hidden"
                    />
                    {isParsingFile ? (
                      <div className="flex flex-col items-center gap-2 text-indigo-600 dark:text-indigo-400">
                        <Loader2 className="w-8 h-8 animate-spin" />
                        <p className="text-sm font-semibold">Đang đọc tệp & phân tích đáp án...</p>
                      </div>
                    ) : (
                      <div className="flex flex-col items-center gap-2">
                        <div className="w-12 h-12 rounded-2xl bg-indigo-100 dark:bg-indigo-900/50 text-indigo-600 dark:text-indigo-300 flex items-center justify-center">
                          <FileUp className="w-6 h-6" />
                        </div>
                        <p className="text-sm font-bold text-slate-900 dark:text-slate-100">
                          Kéo thả tệp vào đây hoặc nhấn để chọn tệp
                        </p>
                        <p className="text-xs text-slate-500 dark:text-slate-400">
                          Hỗ trợ <strong>.pdf</strong>, <strong>.docx</strong> (giữ định dạng in đậm/nghiêng/tô sáng) và <strong>.txt</strong>. Nếu không có ký hiệu đáp án, Gemini AI sẽ tự nhận diện.
                        </p>
                      </div>
                    )}
                  </div>

                  <div className="grid sm:grid-cols-2 gap-4">
                    <input
                      type="text"
                      value={importTitle}
                      onChange={(e) => setImportTitle(e.target.value)}
                      placeholder="Tên bộ đề..."
                      className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                    />
                    <input
                      type="text"
                      value={importSubject}
                      onChange={(e) => setImportSubject(e.target.value)}
                      placeholder="Môn học..."
                      className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                    />
                  </div>

                  <textarea
                    rows={8}
                    value={rawText}
                    onChange={(e) => setRawText(e.target.value)}
                    placeholder={`Hoặc dán nội dung đề thi theo mẫu:\nCâu 1: Thủ đô của Việt Nam là gì?\nA. TP. Hồ Chí Minh\n*B. Hà Nội\nC. Đà Nẵng\nD. Huế`}
                    className="w-full p-3 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 text-sm font-mono focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                  />

                  <button
                    onClick={handleParseText}
                    disabled={isParsingFile}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-sm disabled:opacity-50 transition"
                  >
                    {isParsingFile ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" /> Đang phân tích...
                      </>
                    ) : (
                      'Tách câu hỏi tự động'
                    )}
                  </button>
                </section>
              )}
{importMode === 'lecture' && (
  <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="font-bold text-lg">Tạo đề ôn tập từ file bài giảng</h2>
      <span className="text-[11px] px-2.5 py-1 rounded-full bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 font-semibold">
        .pptx • .pdf • Ảnh slide • Ghi chú
      </span>
    </div>

    <div className="grid sm:grid-cols-2 gap-4">
      <input
        type="text"
        value={lectureTitle}
        onChange={(e) => setLectureTitle(e.target.value)}
        placeholder="Tên đề ôn tập..."
        className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
      />
      <input
        type="text"
        value={lectureSubject}
        onChange={(e) => setLectureSubject(e.target.value)}
        placeholder="Môn học..."
        className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
      />
    </div>

    <div
      onClick={() => !isGeneratingLecture && lectureInputRef.current?.click()}
      className="border-2 border-dashed border-slate-300 dark:border-slate-700 rounded-2xl p-5 text-center cursor-pointer bg-slate-50 dark:bg-slate-950/60 hover:border-indigo-400 transition"
    >
      <input
        ref={lectureInputRef}
        type="file"
        accept=".pptx,.ppt,.pdf,.png,.jpg,.jpeg,.webp,.txt,.md,.docx"
        onChange={(e) => setLectureFile(e.target.files?.[0] || null)}
        className="hidden"
      />
      <FileUp className="w-7 h-7 mx-auto text-indigo-500 mb-1.5" />
      <p className="text-sm font-bold">
        {lectureFile ? lectureFile.name : 'Nhấn để chọn file slide / PDF / ảnh bài giảng'}
      </p>
      <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
        File .ppt cũ nên xuất sang .pptx, .pdf hoặc chụp ảnh từng slide.
      </p>
    </div>

    <div className="flex flex-wrap items-center gap-2">
      {[
        { id: 'auto', label: 'Tự nhận diện' },
        { id: 'chapter', label: 'Theo Chương' },
        { id: 'lesson', label: 'Theo Bài' },
      ].map((opt) => (
        <button
          key={opt.id}
          type="button"
          onClick={() => setLectureStructureHint(opt.id)}
          className={`px-3 py-1.5 rounded-xl text-xs font-semibold border ${
            lectureStructureHint === opt.id
              ? 'bg-indigo-600 text-white border-indigo-600'
              : 'bg-slate-50 dark:bg-slate-950 border-slate-300 dark:border-slate-700'
          }`}
        >
          {opt.label}
        </button>
      ))}
    </div>

    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        {[5, 10, 20, 40, 60, 100].map((n) => (
          <button
            key={n}
            type="button"
            onClick={() => setLectureCount(n)}
            className={`px-3 py-1.5 rounded-xl text-xs font-bold border transition ${
              lectureCount === n
                ? 'bg-indigo-600 text-white border-indigo-600'
                : 'bg-slate-50 dark:bg-slate-950 border-slate-300 dark:border-slate-700'
            }`}
          >
            {n} câu
          </button>
        ))}
        <input
          type="number"
          min={1}
          max={100}
          value={lectureCount}
          onChange={(e) => {
            const raw = Number(e.target.value);
            if (Number.isNaN(raw)) return;
            setLectureCount(Math.max(1, Math.min(100, raw)));
          }}
          className="w-20 px-2.5 py-1.5 rounded-xl text-xs font-bold border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
          title="Nhập số lượng từ 1 đến 100"
        />
        <select
          value={lectureScope}
          onChange={(e) => setLectureScope(e.target.value)}
          className="ml-auto px-3 py-1.5 rounded-xl text-xs font-semibold border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
        >
          <option value="strict">Bám sát slide</option>
          <option value="expand">Bám sát + mở rộng</option>
        </select>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setLectureFillWithAI(false)}
          className={`px-3 py-1.5 rounded-xl text-xs font-semibold border transition ${
            !lectureFillWithAI
              ? 'bg-emerald-600 text-white border-emerald-600'
              : 'bg-slate-50 dark:bg-slate-950 border-slate-300 dark:border-slate-700'
          }`}
        >
          Không bổ sung (tối đa số câu trích được)
        </button>
        <button
          type="button"
          onClick={() => setLectureFillWithAI(true)}
          className={`px-3 py-1.5 rounded-xl text-xs font-semibold border transition ${
            lectureFillWithAI
              ? 'bg-amber-500 text-slate-950 border-amber-500'
              : 'bg-slate-50 dark:bg-slate-950 border-slate-300 dark:border-slate-700'
          }`}
        >
          Thiếu câu → AI bổ sung cho đủ
        </button>
      </div>
    </div>

    <textarea
      rows={4}
      value={lectureNotes}
      onChange={(e) => setLectureNotes(e.target.value)}
      placeholder="Tùy chọn: dán thêm tóm tắt bài giảng hoặc phạm vi chương/slide..."
      className="w-full p-3 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
    />

    <button
      type="button"
      onClick={handleGenerateFromLecture}
      disabled={isGeneratingLecture}
      className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 text-white font-semibold text-sm disabled:opacity-50 transition"
    >
      {isGeneratingLecture ? (
        <>
          <Loader2 className="w-4 h-4 animate-spin" /> Đang trích xuất bài giảng...
        </>
      ) : (
        <>
          <Sparkles className="w-4 h-4" /> Trích xuất câu hỏi ôn tập
        </>
      )}
    </button>
  </section>
)}
              {/* Xem trước danh sách câu hỏi vừa tạo / tách */}
              {draftQuestions.length > 0 && (
                <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-emerald-300 dark:border-emerald-800 shadow-sm space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="font-bold text-base text-emerald-700 dark:text-emerald-400">
                      Xem trước ({draftQuestions.length} câu hỏi sẵn sàng lưu)
                    </h3>

                    <button
  type="button"
  onClick={handleClassifyDraftLevels}
  disabled={isClassifyingLevels}
  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold disabled:opacity-50 transition"
>
  {isClassifyingLevels ? (
    <>
      <Loader2 className="w-4 h-4 animate-spin" /> Đang phân loại...
    </>
  ) : (
    <>
      <Sparkles className="w-4 h-4" /> Phân loại NB / TH / VD
    </>
  )}
</button>
<button
  type="button"
 onClick={() => saveDraftExam()}
  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition"
>
  <Save className="w-4 h-4" /> Lưu vào Kho Đề
</button>
                  </div>
{isTruncatedWarning && (
  <div className="p-3 rounded-xl bg-amber-500/15 border border-amber-500/40 text-amber-800 dark:text-amber-200 text-xs flex items-center gap-2">
    <AlertCircle className="w-4 h-4 shrink-0" />
    <span>Tài liệu quá dài (&gt;35.000 ký tự). AI mới chỉ đọc phần đầu — bạn nên chia nhỏ theo từng chương để đủ câu hỏi.</span>
  </div>
)}
{(() => {
  const unitSummary = buildUnitSummary(draftQuestions);
  const unitMode = detectExamUnitMode(draftQuestions, lectureStructureHint);
  if (unitSummary.length === 0) return null;
  return (
    <div className="p-3.5 rounded-xl bg-indigo-500/10 border border-indigo-500/25 space-y-2">
      <div className="flex items-center justify-between text-xs font-bold text-indigo-700 dark:text-indigo-300">
        <span>
          Phân tích theo {unitMode === 'lesson' ? 'Bài' : unitMode === 'chapter' ? 'Chương' : 'Chương / Bài'}
        </span>
        <span>{unitSummary.length} mục</span>
      </div>
      <div className="flex flex-wrap gap-1.5">
        {unitSummary.map((u) => (
          <span
            key={u.label}
            className="px-2.5 py-1 rounded-lg text-xs font-semibold bg-white/80 dark:bg-slate-900 border border-indigo-500/20"
          >
            {u.label} · {u.count} câu
          </span>
        ))}
      </div>
    </div>
  );
})()}
                  <div className="space-y-3 max-h-[420px] overflow-y-auto pr-1">
                    {draftQuestions.map((q, idx) => {
                      const badge = getLevelBadge(q.level);
                      return (
                        <div
                          key={q.id}
                          className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-sm"
                        >
                          <div className="flex items-center gap-2 mb-1">
                            <span className="font-bold text-indigo-600 dark:text-indigo-400">
                              Câu {idx + 1}:
                            </span>
                           {q.levelClassified && q.level && (
  <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${badge.cls}`}>
    {badge.label}
  </span>
)}
                            {q.detectedBy && (
                              <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-indigo-500/15 text-indigo-700 dark:text-indigo-300">
                                {q.detectedBy === 'bold' && 'In đậm'}
                                {q.detectedBy === 'italic' && 'In nghiêng'}
                                {q.detectedBy === 'highlight' && 'Tô sáng'}
                                {q.detectedBy === 'asterisk' && 'Dấu *'}
                                {q.detectedBy === 'key' && 'Đáp án'}
                                {q.detectedBy === 'ai' && '✨ AI nhận diện'}
                                {q.detectedBy === 'ai-fill' && '✨ AI bổ sung'}
                              </span>
                            )}
                            <button
                              type="button"
                              onClick={() =>
                                setEditQuestionModal({
                                  source: 'draft',
                                  index: idx,
                                  question: q.question || '',
                                  options: [0, 1, 2, 3].map((i) => q.options?.[i] ?? ''),
                                  correctIndex: q.correctIndex ?? 0,
                                  level: ['nb', 'th', 'vd'].includes(q.level) ? q.level : '',
                                  explanation: q.explanation || '',
                                  unitLabel: q.unitLabel || q.chapter || '',
                                })
                              }
                              className="ml-auto inline-flex items-center gap-1 px-2 py-0.5 rounded-lg border border-slate-300 dark:border-slate-700 text-[11px] font-semibold hover:bg-slate-200/70 dark:hover:bg-slate-800"
                              title="Chỉnh sửa câu hỏi này"
                            >
                              <Edit3 className="w-3 h-3" /> Sửa câu
                            </button>
                          </div>
<input
  type="text"
  value={q.unitLabel || q.chapter || ''}
  onChange={(e) => {
    const val = e.target.value.trim();
    setDraftQuestions((prev) =>
      prev.map((item, i) =>
        i === idx
          ? { ...item, unitLabel: val || null, chapter: val || null }
          : item
      )
    );
  }}
  placeholder="Gán Chương / Bài (VD: Chương 2 hoặc Bài 3)..."
  className="mb-2 w-full sm:w-80 px-2.5 py-1 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs"
/>
                          <p className="font-medium text-slate-900 dark:text-slate-100 mb-2">{q.question}</p>
                          <div className="grid sm:grid-cols-2 gap-1.5 text-xs">
                            {q.options.map((opt, oi) => (
                              <div
                                key={oi}
                                className={`px-2.5 py-1.5 rounded-lg border ${
                                  oi === q.correctIndex
                                    ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-800 dark:text-emerald-300 font-semibold'
                                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300'
                                }`}
                              >
                                {LETTERS[oi]}. {opt}
                              </div>
                            ))}
                          </div>
                          {q.explanation && (
                            <p className="mt-2 text-xs text-slate-600 dark:text-slate-400 italic">
                              💡 {q.explanation}
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}
            </div>
          )}

          {/* ---------- TAB 3: LÀM BÀI ---------- */}
         {activeTab === 'lam-bai' && (
  <div>
              {!activeQuiz ? (
                <div className="p-10 text-center rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
                  <PenTool className="w-10 h-10 mx-auto text-indigo-500 mb-2" />
                  <h2 className="font-bold text-lg text-slate-900 dark:text-slate-100">
                    Chưa có bài thi nào đang mở
                  </h2>
                  <p className="text-sm text-slate-600 dark:text-slate-400 mt-1 mb-4">
                    Hãy chọn một đề thi hoặc trộn nhiều đề từ Kho Đề để bắt đầu luyện tập.
                  </p>
                  <button
                    onClick={() => setActiveTab('kho-de')}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-sm transition"
                  >
                    <BookOpen className="w-4 h-4" /> Mở Kho Đề
                  </button>
                </div>
              ) : (
               <div
                className={`space-y-4 ${
                  matrixPosition === 'top'
                    ? 'pt-28 md:pt-32'
                    : matrixPosition === 'left'
                    ? 'md:pl-40'
                    : matrixPosition === 'right'
                    ? 'md:pr-40'
                    : 'pb-32'
                }`}
              >
                  {/* Thanh thông tin bài thi */}
                  <div className="p-4 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
                    <div className="min-w-0">
                      <h2 className="font-bold text-base truncate text-slate-900 dark:text-slate-100">
                        {activeQuiz.title}
                      </h2>
                      <p className="text-xs text-slate-500 dark:text-slate-400">
                        {activeQuiz.mode === 'practice' ? 'Chế độ Luyện tập' : 'Chế độ Thi thử'} •{' '}
                        Đã làm {Object.keys(activeQuiz.answers).length}/{activeQuiz.questions.length} câu
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                     <button
                        onClick={() => setQuizViewMode((m) => (m === 'scroll' ? 'single' : 'scroll'))}
                        className="px-3 py-1.5 rounded-xl bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 text-xs font-semibold hover:opacity-90 transition"
                        title="Đổi kiểu hiển thị câu hỏi"
                      >
                        {quizViewMode === 'scroll' ? 'Chế độ: Cuộn dọc' : 'Chế độ: Từng câu'}
                      </button>
                      <span className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-100 font-mono text-sm font-bold">
                        <Clock className="w-4 h-4 text-indigo-500" />
                        {formatTimer(activeQuiz.elapsedSeconds)}
                      </span>
                      {!activeQuiz.submitted ? (
                        <button
                          onClick={() => setConfirmQuizAction('submit')}
                          className="px-4 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition"
                        >
                          Nộp bài
                        </button>
                      ) : (
                        <button
                         onClick={() => setConfirmQuizAction('exit')}
                          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-slate-200 dark:bg-slate-800 text-slate-800 dark:text-slate-200 text-xs font-semibold"
                        >
                          <RotateCcw className="w-3.5 h-3.5" /> Thoát
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Kết quả sau khi nộp bài + Lưu Bảng xếp hạng */}
                  {activeQuiz.submitted && (() => {
                    const { correct, total, score: scoreNum } = computeQuizScore(activeQuiz);
                    const score = scoreNum.toFixed(2);
                    return (
                      <section className="p-5 rounded-2xl bg-gradient-to-br from-indigo-600 to-violet-700 text-white shadow-lg space-y-4">
                        <div className="flex flex-wrap items-center justify-between gap-4">
                          <div className="flex items-center gap-3">
                            <div className="w-12 h-12 rounded-2xl bg-white/20 flex items-center justify-center">
                              <Award className="w-7 h-7" />
                            </div>
                            <div>
                              <h3 className="text-xl font-extrabold">{score} / 10 điểm</h3>
                              <p className="text-indigo-100 text-sm">
                                Đúng {correct}/{total} câu • Thời gian: {formatTimer(activeQuiz.elapsedSeconds)}
                              </p>
                            </div>
                          </div>

                          <div className="flex flex-wrap items-center gap-2">
                            <input
                              type="text"
                              value={playerName}
                              onChange={(e) => setPlayerName(e.target.value)}
                              placeholder="Tên của bạn..."
                              disabled={activeQuiz.savedToLB}
                              className="px-3 py-2 rounded-xl bg-white/95 text-slate-900 placeholder:text-slate-500 text-sm font-medium focus:outline-none"
                            />
                            <button
                              onClick={saveScoreToLeaderboard}
                              disabled={activeQuiz.savedToLB}
                              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-amber-400 hover:bg-amber-300 text-slate-950 font-bold text-sm disabled:opacity-60 transition"
                            >
                              <Trophy className="w-4 h-4" />
                              {activeQuiz.savedToLB ? 'Đã lưu BXH' : 'Lưu BXH'}
                            </button>
<button
  type="button"
  onClick={retryWrongQuestions}
  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-white text-slate-900 hover:bg-indigo-50 font-bold text-sm transition"
>
  <RotateCcw className="w-4 h-4" /> Làm lại câu sai
</button>
                          </div>
                        </div>
                      </section>
                    );
                  })()}

                  {/* Thẻ câu hỏi (Hỗ trợ cả Cuộn dọc & Từng câu) */}
                  {(quizViewMode === 'scroll'
                    ? activeQuiz.questions.map((q, idx) => ({ q, idx }))
                    : [{ q: activeQuiz.questions[activeQuiz.currentIndex], idx: activeQuiz.currentIndex }]
                  ).map(({ q, idx }) => {
                    if (!q) return null;
                    const userAns = activeQuiz.answers[idx];
                    const showFeedback = activeQuiz.submitted || (activeQuiz.mode === 'practice' && userAns !== undefined);
                    const badge = getLevelBadge(q.level);

                    return (
                      <section
                        key={q.id + '-' + idx}
                        id={`quiz-q-${idx}`}
                        className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-4 scroll-mt-28"
                      >
                        <div className="flex items-center justify-between gap-2 flex-wrap">
                          <div className="flex items-center gap-2">
                            <span className="px-3 py-1 rounded-full bg-indigo-100 dark:bg-indigo-500/20 text-indigo-800 dark:text-indigo-300 text-xs font-bold">
                              Câu {idx + 1} / {activeQuiz.questions.length}
                            </span>
                            {['nb', 'th', 'vd'].includes(q.level) && (
                              <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${badge.cls}`}>
                                {badge.label}
                              </span>
                            )}
                          </div>
                        </div>

                        <p
  style={{ fontSize: `${quizFontSize}px` }}
  className="font-semibold text-slate-900 dark:text-slate-100 leading-relaxed"
>
                          {q.question}
                        </p>

                        <div className="grid gap-2.5">
                          {q.options.map((opt, oi) => {
                            const isPicked = userAns === oi;
                            const isCorrect = q.correctIndex === oi;
                            let cls =
                              'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 hover:border-indigo-400 dark:hover:border-indigo-500';
                            if (showFeedback) {
                              if (isCorrect) {
                                cls =
                                  'border-emerald-500 bg-emerald-50 dark:bg-emerald-950/60 text-emerald-900 dark:text-emerald-200 font-semibold';
                              } else if (isPicked && !isCorrect) {
                                cls =
                                  'border-rose-500 bg-rose-50 dark:bg-rose-950/60 text-rose-900 dark:text-rose-200';
                              }
                            } else if (isPicked) {
                              cls =
                                'border-indigo-600 bg-indigo-50 dark:bg-indigo-950/70 text-indigo-900 dark:text-indigo-200 font-semibold ring-2 ring-indigo-500/30';
                            }

                            return (
                              <button
  key={oi}
  style={{ fontSize: `${Math.max(12, quizFontSize - 1)}px` }}
  onClick={() => handleSelectOption(idx, oi)}
  className={`w-full text-left p-3.5 rounded-xl border transition flex items-center justify-between gap-3 ${cls}`}
>
                                <div className="flex items-start gap-2.5">
                                  <span className="font-bold shrink-0">{LETTERS[oi]}.</span>
                                  <span>{opt}</span>
                                </div>
                                {showFeedback && isCorrect && (
                                  <CheckCircle2 className="w-5 h-5 text-emerald-600 dark:text-emerald-400 shrink-0" />
                                )}
                                {showFeedback && isPicked && !isCorrect && (
                                  <XCircle className="w-5 h-5 text-rose-600 dark:text-rose-400 shrink-0" />
                                )}
                              </button>
                            );
                          })}
                        </div>

                        {/* Hộp giải thích AI */}
                        {showFeedback && activeQuiz.useAI && (
                          <div className="p-4 rounded-xl bg-amber-50 dark:bg-amber-950/40 border border-amber-300 dark:border-amber-700/70 text-amber-950 dark:text-amber-100 space-y-2">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-bold uppercase tracking-wide flex items-center gap-1.5 text-amber-800 dark:text-amber-300">
                                <Sparkles className="w-4 h-4" /> Giải thích đáp án
                              </span>
                              <button
                                onClick={() => handleRequestAIExplain(q)}
                                disabled={loadingAIExplain === q.id}
                                className="text-xs font-semibold px-2.5 py-1 rounded-lg bg-amber-200/80 dark:bg-amber-800/70 text-amber-950 dark:text-amber-100 hover:opacity-90 transition disabled:opacity-50"
                              >
                                {loadingAIExplain === q.id ? 'Đang hỏi Gemini...' : 'Hỏi Gemini giải thích sâu'}
                              </button>
                            </div>
                            <p className="text-sm leading-relaxed">
                              {aiExplanations[q.id] || q.explanation || 'Nhấn nút trên để Gemini API giải thích chi tiết câu này.'}
                            </p>
                          </div>
                        )}

                        {/* Điều hướng trước / sau (chỉ hiện ở chế độ từng câu) */}
                        {quizViewMode === 'single' && (
                          <div className="flex items-center justify-between pt-2 border-t border-slate-100 dark:border-slate-800">
                            <button
                              onClick={() =>
                                setActiveQuiz((prev) => ({
                                  ...prev,
                                  currentIndex: Math.max(0, prev.currentIndex - 1),
                                }))
                              }
                              disabled={idx === 0}
                              className="inline-flex items-center gap-1 px-4 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-100 text-sm font-semibold disabled:opacity-40 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
                            >
                              <ChevronLeft className="w-4 h-4" /> Câu trước
                            </button>
                            <button
                              onClick={() =>
                                setActiveQuiz((prev) => ({
                                  ...prev,
                                  currentIndex: Math.min(prev.questions.length - 1, prev.currentIndex + 1),
                                }))
                              }
                              disabled={idx === activeQuiz.questions.length - 1}
                              className="inline-flex items-center gap-1 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold disabled:opacity-40 transition"
                            >
                              Câu tiếp <ChevronRight className="w-4 h-4" />
                            </button>
                          </div>
                        )}
                      </section>
                    );
                  })}

                  {/* Bảng chọn nhanh câu hỏi */}
                 {/* Thanh ma trận câu hỏi nhỏ gọn + kéo lên đầu/cuối tự dàn ngang */}
                  {(() => {
                    const isTop = matrixPosition === 'top';
                    const isBottom = matrixPosition === 'bottom';
                    const isHorizontal = isTop || isBottom;
                    const hasCustomPos = matrixCoords.x !== null && matrixCoords.y !== null;

                    const customStyle =
                      hasCustomPos && (isDraggingMatrix || !isHorizontal)
                        ? { left: `${matrixCoords.x}px`, top: `${matrixCoords.y}px`, right: 'auto', bottom: 'auto', transform: 'none' }
                        : undefined;

                    const posClass = isTop
                      ? 'fixed top-28 left-1/2 -translate-x-1/2 z-40 w-[min(92vw,720px)] max-h-24 overflow-y-auto'
                      : isBottom
                      ? 'fixed bottom-3 left-1/2 -translate-x-1/2 z-40 w-[min(92vw,720px)] max-h-24 overflow-y-auto'
                      : matrixPosition === 'left'
                      ? 'fixed left-2 top-1/2 -translate-y-1/2 z-40 w-36 max-h-[65vh] overflow-y-auto'
                      : 'fixed right-2 top-1/2 -translate-y-1/2 z-40 w-36 max-h-[65vh] overflow-y-auto';

                    return (
                      <aside
                        style={customStyle}
                        className={`${posClass} p-2 rounded-xl bg-white/95 dark:bg-slate-900/95 backdrop-blur border ${
                          isDraggingMatrix
                            ? 'border-indigo-500 ring-2 ring-indigo-500/30'
                            : 'border-slate-200 dark:border-slate-700'
                        } shadow-xl space-y-1.5 select-none`}
                      >
                        <div
                          onPointerDown={handleMatrixPointerDown}
                          className="flex items-center justify-between gap-1 border-b border-slate-100 dark:border-slate-800 pb-1 cursor-move touch-none"
                          title="Kéo lên đầu/xuống cuối để xếp hàng ngang"
                        >
                          <span className="text-[10px] font-bold text-slate-600 dark:text-slate-300 whitespace-nowrap">
                            ⋮⋮ Câu
                          </span>
                          <div className="flex items-center gap-0.5" onPointerDown={(e) => e.stopPropagation()}>
                            <button
                              type="button"
                              onClick={() => setQuizFontSize((s) => Math.max(12, s - 1))}
                              className="px-1 py-0.5 rounded text-[9px] font-bold bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200"
                              title="Giảm cỡ chữ câu hỏi & đáp án"
                            >
                              A-
                            </button>
                            <button
                              type="button"
                              onClick={() => setQuizFontSize((s) => Math.min(26, s + 1))}
                              className="px-1 py-0.5 rounded text-[9px] font-bold bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200"
                              title="Tăng cỡ chữ câu hỏi & đáp án"
                            >
                              A+
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setMatrixCoords({ x: null, y: null });
                                setMatrixPosition(isHorizontal ? 'right' : 'top');
                              }}
                              className="px-1 py-0.5 rounded text-[9px] font-bold bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300"
                              title="Đổi nhanh Dọc / Đầu trang"
                            >
                              {isHorizontal ? 'Dọc' : 'Ngang'}
                            </button>
                          </div>
                        </div>

                        <div
                          className={
                            isHorizontal
                              ? 'flex flex-wrap gap-1 justify-center'
                              : 'grid grid-cols-5 gap-1'
                          }
                        >
                          {activeQuiz.questions.map((q, qi) => {
                            const ans = activeQuiz.answers[qi];
                            const isCurr = qi === activeQuiz.currentIndex;
                            let btnCls =
                              'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200 border-transparent';
                            if (activeQuiz.submitted || (activeQuiz.mode === 'practice' && ans !== undefined)) {
                              btnCls =
                                ans === q.correctIndex
                                  ? 'bg-emerald-600 text-white'
                                  : 'bg-rose-600 text-white';
                            } else if (ans !== undefined) {
                              btnCls = 'bg-indigo-600 text-white';
                            }
                            return (
                              <button
                                key={q.id + '-' + qi}
                                type="button"
                                onClick={() => {
                                  setActiveQuiz((prev) => ({ ...prev, currentIndex: qi }));
                                  if (quizViewMode === 'scroll') {
                                    document
                                      .getElementById(`quiz-q-${qi}`)
                                      ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                                  }
                                }}
                                className={`h-6 ${
                                  isHorizontal ? 'min-w-[26px] px-1' : 'w-full'
                                } rounded text-[10px] font-bold border transition flex items-center justify-center ${btnCls} ${
                                  isCurr ? 'ring-2 ring-indigo-500' : ''
                                }`}
                              >
                                {qi + 1}
                              </button>
                            );
                          })}
                        </div>
                      </aside>
                    );
                  })()}
                </div>
              )}
            </div>
          )}

          {/* ---------- TAB QUẢN LÝ KHÁCH (CHỈ CHỦ) ---------- */}
        {activeTab === 'quan-ly-khach' && userRole === 'owner' && (
          <div className="space-y-5">
            <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-4">
              <h2 className="font-bold text-lg flex items-center gap-2">
                <User className="w-5 h-5 text-indigo-500" /> Tạo tài khoản Khách mới
              </h2>
              <form onSubmit={handleCreateGuestAccount} className="grid sm:grid-cols-4 gap-3">
                <input
                  type="text"
                  value={newGuestUser}
                  onChange={(e) => setNewGuestUser(e.target.value)}
                  placeholder="Tên đăng nhập (vd: sv01)"
                  className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                />
                <input
                  type="password"
                  value={newGuestPass}
                  onChange={(e) => setNewGuestPass(e.target.value)}
                  placeholder="Mật khẩu"
                  className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                />
                <input
                  type="text"
                  value={newGuestName}
                  onChange={(e) => setNewGuestName(e.target.value)}
                  placeholder="Tên hiển thị (tùy chọn)"
                  className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                />
                <button
                  type="submit"
                  className="px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-sm transition"
                >
                  + Tạo tài khoản
                </button>
              </form>
            </section>

            <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-3">
              <h3 className="font-bold text-base">
                Danh sách tài khoản Khách ({guestAccounts.length})
              </h3>
              {guestAccounts.length === 0 ? (
                <p className="text-sm text-slate-500">Chưa có tài khoản khách nào.</p>
              ) : (
                <div className="divide-y divide-slate-100 dark:divide-slate-800">
                  {guestAccounts.map((acc) => (
                    <div key={acc.id} className="py-3 flex flex-col sm:flex-row sm:items-start justify-between gap-3 text-sm">
                      <div className="min-w-0 flex-1">
                        <p className="font-bold">{acc.displayName || acc.username}</p>
                        <p className="text-xs text-slate-500 font-mono flex flex-wrap items-center gap-2 mt-0.5">
                          <span>User: {acc.username}</span>
                          <span>•</span>
                          {acc.passwordHash ? (
                            <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-sans font-semibold text-[10px]">
                              Mật khẩu đã mã hóa SHA-256
                            </span>
                          ) : (
                            <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-800 dark:text-amber-300 font-sans font-semibold text-[10px]">
                              Mật khẩu cũ (chưa mã hóa — nên đặt lại)
                            </span>
                          )}
                        </p>
                        <div className="flex flex-wrap gap-1.5 mt-2">
                        {allSubjects
                          .filter((s) => s !== 'Tất cả môn học')
                          .map((sub) => {
                            const isAllowed =
                              Array.isArray(acc.allowedSubjects) &&
                              acc.allowedSubjects.includes(sub);
                            return (
                              <button
                                key={sub}
                                type="button"
                                onClick={() => handleToggleGuestSubject(acc, sub)}
                                className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition ${
                                  isAllowed
                                    ? 'bg-emerald-600 text-white border-emerald-600'
                                    : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700'
                                }`}
                              >
                                {isAllowed ? '✓ ' : '+ '}
                                {sub}
                              </button>
                            );
                          })}
                        <span className="text-[10px] text-slate-400 self-center ml-1">
                          {!acc.allowedSubjects || acc.allowedSubjects.length === 0
                            ? '(Chưa được xem môn nào)'
                            : '(Chỉ xem môn màu xanh)'}
                        </span>
                      </div>

                      <div className="flex gap-2 mt-2">
                        <input
                          type="text"
                          placeholder="Gõ tên môn tự đặt rồi nhấn Enter (vd: Giải phẫu)..."
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              e.preventDefault();
                              const val = e.currentTarget.value.trim();
                              if (val) {
                                handleToggleGuestSubject(acc, val);
                                e.currentTarget.value = '';
                              }
                            }
                          }}
                          className="flex-1 px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                        />
                       </div>
                      </div>
                      <div className="flex items-center gap-2 shrink-0 self-end sm:self-start">
                        <button
                          type="button"
                          onClick={() =>
                            setResetPassModal({
                              username: acc.username,
                              displayName: acc.displayName || acc.username,
                              newPass: '',
                            })
                          }
                          className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800"
                          title="Đặt lại mật khẩu"
                        >
                          <KeyRound className="w-4 h-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteGuestAccount(acc.username)}
                          className="p-2 rounded-xl border border-rose-200 dark:border-rose-900/60 text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/40"
                          title="Xóa tài khoản"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}{/* ---------- TAB 4: THỐNG KÊ & BẢNG XẾP HẠNG ---------- */}
          {activeTab === 'thong-ke' && (
            <div className="space-y-5">
              {/* KPI Cards */}
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {[
                  { label: 'Lượt làm bài', value: stats.attempts, color: 'text-indigo-600 dark:text-indigo-400' },
                  { label: 'Điểm trung bình', value: stats.avgScore, color: 'text-sky-600 dark:text-sky-400' },
                  { label: 'Điểm cao nhất', value: stats.bestScore, color: 'text-emerald-600 dark:text-emerald-400' },
                  { label: 'Tổng số câu', value: stats.totalAnswered, color: 'text-amber-600 dark:text-amber-400' },
                ].map((item) => (
                  <div
                    key={item.label}
                    className="p-4 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm"
                  >
                    <p className="text-xs font-semibold text-slate-500 dark:text-slate-400">{item.label}</p>
                    <p className={`text-2xl font-extrabold mt-1 ${item.color}`}>{item.value}</p>
                  </div>
                ))}
              </div>
{(() => {
  const unitStatsMap = new Map();
  exams.forEach((ex) => {
    (ex.questions || []).forEach((q) => {
      const label = normalizeUnitLabel(q);
      if (!label) return;
      const cur = unitStatsMap.get(label) || { label, total: 0 };
      cur.total += 1;
      unitStatsMap.set(label, cur);
    });
  });
  const rows = Array.from(unitStatsMap.values());
  if (rows.length === 0) return null;
  return (
    <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-3">
      <h2 className="font-bold text-base">Phân bổ câu hỏi theo Chương / Bài</h2>
      <div className="flex flex-wrap gap-2">
        {rows.map((r) => (
          <span
            key={r.label}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-indigo-500/10 text-indigo-700 dark:text-indigo-300 border border-indigo-500/20"
          >
            {r.label} · {r.total} câu
          </span>
        ))}
      </div>
    </section>
  );
})()}
              {/* Bảng xếp hạng người chơi (Firebase) */}
              <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-3">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <h2 className="font-bold text-lg flex items-center gap-2 text-slate-900 dark:text-slate-100">
                    <Trophy className="w-5 h-5 text-amber-500" /> Bảng xếp hạng người chơi
                  </h2>
                  <span className="text-xs px-2.5 py-1 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                    {isFirebaseConfigured && isOnline ? 'Đồng bộ trực tuyến (Firebase)' : 'Dữ liệu cục bộ'}
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left">
                    <thead>
                      <tr className="border-b border-slate-200 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400 uppercase">
                        <th className="py-2.5 pr-3">Hạng</th>
                        <th className="py-2.5 pr-3">Người chơi</th>
                        <th className="py-2.5 pr-3">Bộ đề</th>
                        <th className="py-2.5 pr-3 text-right">Điểm</th>
                        <th className="py-2.5 text-right">Thời gian</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                      {leaderboard.slice(0, 15).map((row, idx) => (
                        <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                          <td className="py-3 pr-3 font-bold">
                            {idx === 0 ? '🥇' : idx === 1 ? '🥈' : idx === 2 ? '🥉' : `#${idx + 1}`}
                          </td>
                          <td className="py-3 pr-3 font-semibold text-slate-900 dark:text-slate-100">
                            {row.name}
                          </td>
                          <td className="py-3 pr-3 text-slate-600 dark:text-slate-400 text-xs">
                            {row.examTitle || 'Đề tổng hợp'}
                          </td>
                          <td className="py-3 pr-3 text-right font-bold text-indigo-600 dark:text-indigo-400">
                            {Number(row.score || 0).toFixed(2)}
                          </td>
                          <td className="py-3 text-right font-mono text-xs text-slate-600 dark:text-slate-300">
                            {formatTimer(row.timeSeconds || 0)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Lịch sử làm bài gần đây */}
              <section className="p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm space-y-3">
                <div className="flex items-center justify-between gap-2">
  <h2 className="font-bold text-base text-slate-900 dark:text-slate-100">Lịch sử làm bài gần đây</h2>
  {userRole === 'owner' && history.length > 0 && (
    <button
      type="button"
      onClick={handleClearHistory}
      className="text-xs font-semibold text-rose-600 dark:text-rose-400 hover:underline"
    >
      Xóa lịch sử
    </button>
  )}
</div>
                {history.length === 0 ? (
                  <p className="text-sm text-slate-500 dark:text-slate-400">
                    Bạn chưa hoàn thành bài thi nào trong phiên này.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {history.map((h) => (
                      <div
                        key={h.id}
                        className="p-3 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 text-sm"
                      >
                        <div>
                          <p className="font-semibold text-slate-900 dark:text-slate-100">{h.title}</p>
                          <p className="text-xs text-slate-500 dark:text-slate-400">
                            {h.date} • {h.mode === 'practice' ? 'Luyện tập' : 'Thi thử'}
                          </p>
                        </div>
                        <div className="flex items-center gap-3">
                          <span className="text-xs font-mono text-slate-600 dark:text-slate-300">
                            {formatTimer(h.timeSeconds)}
                          </span>
                          <span className="px-2.5 py-1 rounded-lg bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-bold">
                            {h.score}đ ({h.correct}/{h.total})
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            </div>
          )}
        </main>

        {/* ==================== NÚT CUỘN NHANH LÊN ĐẦU TRANG (GẦN MÉP DƯỚI CHO ĐIỆN THOẠI) ==================== */}
        {showScrollTop && (
          <button
            onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
            className="fixed right-4 bottom-4 z-50 w-12 h-12 rounded-full bg-indigo-600 hover:bg-indigo-500 text-white shadow-xl flex items-center justify-center transition active:scale-95"
            title="Cuộn lên đầu trang"
            aria-label="Cuộn lên đầu trang"
          >
            <ArrowUp className="w-5 h-5" />
          </button>
        )}

        {/* ==================== MODAL CẤU HÌNH BÀI LÀM (DÙNG CHO CẢ ĐỀ LẺ & ĐỀ TRỘN) ==================== */}
        {configModal && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setConfigModal(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-lg rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="font-bold text-lg text-slate-900 dark:text-slate-100">
                    Cấu hình bài làm
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    {configModal.title} • Tổng cộng {configModal.questions.length} câu hỏi
                  </p>
                </div>
                <button
                  onClick={() => setConfigModal(null)}
                  className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 dark:text-slate-300"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              {/* Chế độ làm bài */}
              <div>
                <label className="block text-xs font-bold text-slate-700 dark:text-slate-300 mb-1.5">
                  Chế độ làm bài
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {[
                    { id: 'practice', label: 'Luyện tập (xem ngay)' },
                    { id: 'exam', label: 'Thi thử (nộp cuối)' },
                  ].map((m) => (
                    <button
                      key={m.id}
                      onClick={() => setQuizConfig({ ...quizConfig, mode: m.id })}
                      className={`py-2.5 px-3 rounded-xl text-xs font-semibold border transition ${
                        quizConfig.mode === m.id
                          ? 'bg-indigo-600 text-white border-indigo-600'
                          : 'bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 border-slate-300 dark:border-slate-700'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Thứ tự câu hỏi */}
              <div>
                <label className="block text-xs font-bold text-slate-700 dark:text-slate-300 mb-1.5">
                  Thứ tự câu hỏi
                </label>
                <div className="grid gap-2">
                  {[
                    { id: 'original', label: 'Thứ tự gốc' },
                    { id: 'random', label: 'Trộn ngẫu nhiên câu & đáp án' },
                    { id: 'level', label: 'Theo mức độ (40% Nhận biết / 40% Thông hiểu / 20% Vận dụng)' },
                  ].map((o) => (
                    <button
                      key={o.id}
                      onClick={() => setQuizConfig({ ...quizConfig, order: o.id })}
                      className={`py-2.5 px-3 rounded-xl text-left text-xs font-semibold border transition ${
                        quizConfig.order === o.id
                          ? 'bg-indigo-600 text-white border-indigo-600'
                          : 'bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 border-slate-300 dark:border-slate-700'
                      }`}
                    >
                      {o.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Số lượng câu hỏi */}
              <div>
                <label className="block text-xs font-bold text-slate-700 dark:text-slate-300 mb-1.5">
                  Số lượng câu hỏi
                </label>
                <div className="flex flex-wrap gap-2">
                  {[10, 20, 40, 60, 100, 'all'].map((cnt) => (
                    <button
                      key={cnt}
                      onClick={() => setQuizConfig({ ...quizConfig, count: cnt })}
                      className={`px-3 py-2 rounded-xl text-xs font-bold border transition ${
                        quizConfig.count === cnt
                          ? 'bg-indigo-600 text-white border-indigo-600'
                          : 'bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 border-slate-300 dark:border-slate-700'
                      }`}
                    >
                      {cnt === 'all' ? `Tất cả (${configModal.questions.length})` : `${cnt} câu`}
                    </button>
                  ))}
                </div>
              </div>

              {/* Giải thích bằng AI */}
              <div>
                <label className="block text-xs font-bold text-slate-700 dark:text-slate-300 mb-1.5">
                  Giải thích bằng AI
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {[
                    { val: true, label: 'Có giải thích' },
                    { val: false, label: 'Tắt giải thích' },
                  ].map((opt) => (
                    <button
                      key={String(opt.val)}
                      onClick={() => setQuizConfig({ ...quizConfig, useAI: opt.val })}
                      className={`py-2.5 px-3 rounded-xl text-xs font-semibold border transition ${
                        quizConfig.useAI === opt.val
                          ? 'bg-amber-500 text-slate-950 border-amber-500'
                          : 'bg-slate-50 dark:bg-slate-950 text-slate-700 dark:text-slate-200 border-slate-300 dark:border-slate-700'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
{(() => {
  const summary = buildUnitSummary(configModal.questions || []);
  if (summary.length === 0) return null;
  const mode = detectExamUnitMode(configModal.questions || [], 'auto');
  const unitHeading =
    mode === 'lesson'
      ? 'Chọn bài ôn tập'
      : mode === 'chapter'
        ? 'Chọn chương ôn tập'
        : 'Chọn chương / bài';
  return (
    <div>
      <div className="flex items-center justify-between mb-1.5">
        <label className="text-xs font-bold text-slate-700 dark:text-slate-300">
          {unitHeading}
        </label>
        {selectedUnits.length > 0 && (
          <button
            type="button"
            onClick={() => setSelectedUnits([])}
            className="text-[11px] font-semibold text-indigo-600 dark:text-indigo-400"
          >
            Tất cả
          </button>
        )}
      </div>
      <div className="flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
        {summary.map((u) => {
          const active = selectedUnits.includes(u.label);
          return (
            <button
              key={u.label}
              type="button"
              onClick={() =>
                setSelectedUnits((prev) =>
                  prev.includes(u.label)
                    ? prev.filter((x) => x !== u.label)
                    : [...prev, u.label]
                )
              }
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border transition ${
                active
                  ? 'bg-indigo-600 text-white border-indigo-600'
                  : 'bg-slate-50 dark:bg-slate-950 border-slate-300 dark:border-slate-700'
              }`}
            >
              {u.label} ({u.count})
            </button>
          );
        })}
      </div>
    </div>
  );
})()}
              <div className="flex justify-end gap-2 pt-2">
                <button
                  onClick={() => setConfigModal(null)}
                  className="px-4 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 text-sm font-semibold"
                >
                  Hủy
                </button>
                <button
                  onClick={startQuiz}
                  className="px-5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold inline-flex items-center gap-1.5 transition"
                >
                  <Play className="w-4 h-4" /> Bắt đầu làm bài
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ==================== MODAL XEM TRƯỚC ĐỀ ==================== */}
        {previewExam && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setPreviewExam(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-2xl max-h-[85vh] flex flex-col rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl overflow-hidden">
              <div className="p-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
                <div>
                  <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">{previewExam.title}</h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    {previewExam.subject} • {previewExam.questions.length} câu hỏi
                  </p>
                </div>
                <button
                  onClick={() => setPreviewExam(null)}
                  className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 dark:text-slate-300"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
              <div className="p-4 overflow-y-auto space-y-3">
                {previewExam.questions.map((q, idx) => (
                  <div
                    key={q.id}
                    className="p-3 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-sm"
                  >
                    <div className="flex items-start justify-between gap-2 mb-1.5">
                      <p className="font-semibold text-slate-900 dark:text-slate-100">
                        Câu {idx + 1}: {q.question}
                      </p>
                      {userRole === 'owner' && (
                        <button
                          type="button"
                          onClick={() =>
                            setEditQuestionModal({
                              source: 'exam',
                              examId: previewExam.id,
                              index: idx,
                              question: q.question || '',
                              options: [0, 1, 2, 3].map((i) => q.options?.[i] ?? ''),
                              correctIndex: q.correctIndex ?? 0,
                              level: ['nb', 'th', 'vd'].includes(q.level) ? q.level : '',
                              explanation: q.explanation || '',
                              unitLabel: q.unitLabel || q.chapter || '',
                            })
                          }
                          className="shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-slate-300 dark:border-slate-700 text-[11px] font-semibold hover:bg-slate-200/70 dark:hover:bg-slate-800"
                          title="Chỉnh sửa câu hỏi"
                        >
                          <Edit3 className="w-3 h-3" /> Sửa
                        </button>
                      )}
                    </div>
                    <div className="grid sm:grid-cols-2 gap-1 text-xs">
                      {q.options.map((opt, oi) => (
                        <div
                          key={oi}
                          className={
                            oi === q.correctIndex
                              ? 'text-emerald-700 dark:text-emerald-400 font-semibold'
                              : 'text-slate-600 dark:text-slate-300'
                          }
                        >
                          {LETTERS[oi]}. {opt}
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ==================== MODAL ĐỔI TÊN / MÔN HỌC ==================== */}
        {editExamModal && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setEditExamModal(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-md rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4">
              <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">Đổi tên / môn học</h3>
              <div className="space-y-3">
                <input
                  type="text"
                  value={editExamModal.title}
                  onChange={(e) => setEditExamModal({ ...editExamModal, title: e.target.value })}
                  placeholder="Tên đề thi"
                  className="w-full px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
                <input
                  type="text"
                  value={editExamModal.subject}
                  onChange={(e) => setEditExamModal({ ...editExamModal, subject: e.target.value })}
                  placeholder="Môn học"
                  className="w-full px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
              </div>
              <div className="flex justify-end gap-2">
                <button
                  onClick={() => setEditExamModal(null)}
                  className="px-4 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 text-sm font-semibold"
                >
                  Hủy
                </button>
                <button
                  onClick={saveEditExam}
                  className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold"
                >
                  Lưu thay đổi
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ==================== MODAL XÁC NHẬN XÓA ==================== */}
        {deleteExamModal && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setDeleteExamModal(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-sm rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4">
              <div className="flex items-start gap-3">
                <AlertCircle className="w-6 h-6 text-rose-500 shrink-0 mt-0.5" />
                <div>
                  <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">Xác nhận xóa đề</h3>
                  <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
                   Bạn có chắc muốn xóa đề &ldquo;{deleteExamModal.title}&rdquo; không?
                  </p>
                </div>
              </div>
              <div className="flex justify-end gap-2">
                <button
                  onClick={() => setDeleteExamModal(null)}
                  className="px-4 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 text-sm font-semibold"
                >
                  Hủy
                </button>
                <button
                  onClick={confirmDeleteExam}
                  className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-sm font-semibold"
                >
                  Xóa đề
                </button>
              </div>
            </div>
          </div>
        )}
{/* ==================== MODAL CHỐNG TRÙNG CÂU HỎI ==================== */}
        {duplicateModal && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setDuplicateModal(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-md rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4">
              <div className="flex items-start gap-3">
                <AlertCircle className="w-6 h-6 text-amber-500 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">
                    Phát hiện {duplicateModal.matches.length} câu hỏi trùng với Kho Đề
                  </h3>
                  <p className="text-xs text-slate-600 dark:text-slate-400">
                    Ví dụ trùng: {duplicateModal.matches[0]?.existingExamTitle} ({duplicateModal.matches[0]?.existingSubject}).
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setDuplicateModal(null)}
                  className="px-3.5 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-xs font-semibold"
                >
                  Hủy
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const dupSet = new Set(duplicateModal.matches.map((m) => m.draftIdx));
                    const filtered = duplicateModal.pendingQuestions.filter((_, i) => !dupSet.has(i));
                    setDuplicateModal(null);
                    if (filtered.length === 0) {
                      showToast('Tất cả câu đều trùng, không có câu mới để lưu.', 'info');
                      return;
                    }
                    saveDraftExam(filtered, true);
                  }}
                  className="px-3.5 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-bold"
                >
                  Bỏ câu trùng & lưu
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const pending = duplicateModal.pendingQuestions;
                    setDuplicateModal(null);
                    saveDraftExam(pending, true);
                  }}
                  className="px-3.5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold"
                >
                  Vẫn lưu tất cả
                </button>
              </div>
            </div>
          </div>
        )}
      {/* ==================== MODAL XÁC NHẬN NỘP / THOÁT BÀI ==================== */}
        {confirmQuizAction && activeQuiz && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setConfirmQuizAction(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-sm rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4">
              <div className="flex items-start gap-3">
                <AlertCircle className="w-6 h-6 text-amber-500 shrink-0 mt-0.5" />
                <div>
                  <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">
                    {confirmQuizAction === 'submit' ? 'Xác nhận nộp bài?' : 'Xác nhận thoát bài?'}
                  </h3>
                  <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
                    {confirmQuizAction === 'submit'
                      ? `Bạn đã làm ${Object.keys(activeQuiz.answers).length}/${activeQuiz.questions.length} câu. Sau khi nộp sẽ chấm điểm và khóa sửa đáp án.`
                      : 'Bạn có chắc muốn thoát khỏi màn hình làm bài hiện tại không?'}
                  </p>
                </div>
              </div>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setConfirmQuizAction(null)}
                  className="px-4 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 text-sm font-semibold"
                >
                  Ở lại
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const action = confirmQuizAction;
                    setConfirmQuizAction(null);
                    if (action === 'submit') submitQuiz();
                    else setActiveQuiz(null);
                  }}
                  className={`px-4 py-2 rounded-xl text-white text-sm font-semibold ${
                    confirmQuizAction === 'submit'
                      ? 'bg-emerald-600 hover:bg-emerald-500'
                      : 'bg-rose-600 hover:bg-rose-500'
                  }`}
                >
                  {confirmQuizAction === 'submit' ? 'Chắc chắn nộp' : 'Chắc chắn thoát'}
                </button>
              </div>
            </div>
          </div>
        )}
        {/* ==================== MODAL CHIA SẺ ĐỀ THI ==================== */}
        {shareModal && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setShareModal(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-lg rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="font-bold text-base text-slate-900 dark:text-slate-100 flex items-center gap-2">
                    <Share2 className="w-4 h-4 text-indigo-500" /> Chia sẻ đề thi
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">{shareModal.title}</p>
                </div>
                <button
                  type="button"
                  onClick={() => setShareModal(null)}
                  className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 dark:text-slate-300"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              {shareModal.loading ? (
                <div className="py-8 flex flex-col items-center gap-2 text-indigo-600 dark:text-indigo-400">
                  <Loader2 className="w-7 h-7 animate-spin" />
                  <p className="text-xs font-semibold">Đang tạo liên kết & mã di động...</p>
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="flex items-center gap-2 text-xs font-semibold">
                    {shareModal.isOnlineSaved ? (
                      <span className="px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                        ✓ Đã đồng bộ lên Firestore
                      </span>
                    ) : (
                      <span className="px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-800 dark:text-amber-300">
                        Chỉ dùng mã di động offline (QM2/QM1)
                      </span>
                    )}
                  </div>

                  {shareModal.isOnlineSaved && (
                    <>
                      <div className="space-y-1">
                        <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                          Liên kết chia sẻ trực tuyến
                        </label>
                        <div className="flex gap-2">
                          <input
                            type="text"
                            readOnly
                            value={shareModal.url}
                            className="flex-1 px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs font-mono"
                          />
                          <button
                            type="button"
                            onClick={() => handleCopyFallback(shareModal.url, setCopiedShareUrl, 'liên kết chia sẻ')}
                            className="px-3 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold inline-flex items-center gap-1"
                          >
                            {copiedShareUrl ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                            {copiedShareUrl ? 'Đã chép' : 'Chép'}
                          </button>
                        </div>
                      </div>

                      <div className="space-y-1">
                        <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                          Mã ngắn Firestore
                        </label>
                        <div className="flex gap-2">
                          <input
                            type="text"
                            readOnly
                            value={shareModal.shareId}
                            className="flex-1 px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs font-mono"
                          />
                          <button
                            type="button"
                            onClick={() => handleCopyFallback(shareModal.shareId, setCopiedShareId, 'mã ngắn Firestore')}
                            className="px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-xs font-semibold inline-flex items-center gap-1 hover:bg-slate-100 dark:hover:bg-slate-800"
                          >
                            {copiedShareId ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                            {copiedShareId ? 'Đã chép' : 'Chép'}
                          </button>
                        </div>
                      </div>
                    </>
                  )}

                  {shareModal.portableCode && (
                    <div className="space-y-1">
                      <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                        Mã di động tự chứa ({shareModal.portableCode.startsWith('QM2:') ? 'QM2 - đã nén gzip' : 'QM1'})
                      </label>
                      <textarea
                        readOnly
                        rows={4}
                        value={shareModal.portableCode}
                        className="w-full p-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-[11px] font-mono break-all"
                      />
                      <button
                        type="button"
                        onClick={() => handleCopyFallback(shareModal.portableCode, setCopiedPortable, 'mã di động')}
                        className="w-full py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5"
                      >
                        {copiedPortable ? <Check className="w-4 h-4" /> : <Copy className="w-4 h-4" />}
                        {copiedPortable ? 'Đã sao chép mã di động' : 'Sao chép mã di động'}
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* ==================== MODAL SỬA CÂU HỎI ==================== */}
        {editQuestionModal && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setEditQuestionModal(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div className="w-full max-w-2xl max-h-[90vh] overflow-y-auto rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">
                  Chỉnh sửa câu {editQuestionModal.index + 1}
                </h3>
                <button
                  type="button"
                  onClick={() => setEditQuestionModal(null)}
                  className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 dark:text-slate-300"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              <div className="space-y-3">
                <div>
                  <label className="block text-xs font-semibold mb-1">Nội dung câu hỏi</label>
                  <textarea
                    rows={3}
                    value={editQuestionModal.question}
                    onChange={(e) => setEditQuestionModal({ ...editQuestionModal, question: e.target.value })}
                    className="w-full p-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                  />
                </div>

                <div className="space-y-2">
                  <label className="block text-xs font-semibold">Đáp án (chọn đáp án đúng)</label>
                  {[0, 1, 2, 3].map((oi) => (
                    <div key={oi} className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setEditQuestionModal({ ...editQuestionModal, correctIndex: oi })}
                        className={`w-9 h-9 rounded-xl text-xs font-bold border shrink-0 transition ${
                          editQuestionModal.correctIndex === oi
                            ? 'bg-emerald-600 text-white border-emerald-600'
                            : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
                        }`}
                        title="Đánh dấu là đáp án đúng"
                      >
                        {LETTERS[oi]}
                      </button>
                      <input
                        type="text"
                        value={editQuestionModal.options[oi] ?? ''}
                        onChange={(e) => {
                          const nextOpts = [...editQuestionModal.options];
                          nextOpts[oi] = e.target.value;
                          setEditQuestionModal({ ...editQuestionModal, options: nextOpts });
                        }}
                        className="flex-1 px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
                      />
                    </div>
                  ))}
                </div>

                <div className="grid sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-semibold mb-1">Mức độ</label>
                    <select
                      value={editQuestionModal.level}
                      onChange={(e) => setEditQuestionModal({ ...editQuestionModal, level: e.target.value })}
                      className="w-full px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm"
                    >
                      <option value="">Chưa phân loại</option>
                      <option value="nb">Nhận biết</option>
                      <option value="th">Thông hiểu</option>
                      <option value="vd">Vận dụng</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-semibold mb-1">Chương / Bài</label>
                    <input
                      type="text"
                      value={editQuestionModal.unitLabel}
                      onChange={(e) => setEditQuestionModal({ ...editQuestionModal, unitLabel: e.target.value })}
                      placeholder="VD: Chương 1: Đạo hàm"
                      className="w-full px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-xs font-semibold mb-1">Giải thích</label>
                  <textarea
                    rows={2}
                    value={editQuestionModal.explanation}
                    onChange={(e) => setEditQuestionModal({ ...editQuestionModal, explanation: e.target.value })}
                    className="w-full p-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm"
                  />
                </div>
              </div>

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setEditQuestionModal(null)}
                  className="px-4 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-sm font-semibold"
                >
                  Hủy
                </button>
                <button
                  type="button"
                  onClick={saveEditedQuestion}
                  className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold"
                >
                  Lưu câu hỏi
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ==================== MODAL ĐẶT LẠI MẬT KHẨU KHÁCH ==================== */}
        {resetPassModal && (
          <div
            onClick={(e) => { if (e.target === e.currentTarget) setResetPassModal(null); }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <form
              onSubmit={handleResetGuestPassword}
              className="w-full max-w-sm rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl p-5 space-y-4"
            >
              <div>
                <h3 className="font-bold text-base text-slate-900 dark:text-slate-100">Đặt lại mật khẩu</h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Tài khoản: {resetPassModal.displayName} ({resetPassModal.username})
                </p>
              </div>
              <input
                type="password"
                value={resetPassModal.newPass}
                onChange={(e) => setResetPassModal({ ...resetPassModal, newPass: e.target.value })}
                placeholder="Nhập mật khẩu mới..."
                className="w-full px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-sm focus:ring-2 focus:ring-indigo-500 focus:outline-none"
              />
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setResetPassModal(null)}
                  className="px-4 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-sm font-semibold"
                >
                  Hủy
                </button>
                <button
                  type="submit"
                  className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold"
                >
                  Cập nhật
                </button>
              </div>
            </form>
          </div>
        )}

  {/* ==================== TOAST THÔNG BÁO ==================== */}
        {toast && (
          <div className="fixed bottom-20 left-1/2 -translate-x-1/2 z-50 px-4 py-2.5 rounded-xl bg-slate-900 text-white dark:bg-white dark:text-slate-900 text-xs sm:text-sm font-semibold shadow-xl flex items-center gap-2 max-w-[90vw]">
            {toast.type === 'success' && <CheckCircle2 className="w-4 h-4 text-emerald-400 dark:text-emerald-600 shrink-0" />}
            {toast.type === 'error' && <AlertCircle className="w-4 h-4 text-rose-400 dark:text-rose-600 shrink-0" />}
            <span>{toast.message}</span>
          </div>
        )}
      </div>
    </div>
  );
}