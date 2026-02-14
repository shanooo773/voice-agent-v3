import React, { useEffect, useRef, useState } from "react";
import "./App.css";

const WS_URL = "ws://localhost:7860/ws/audio";

const RMS_SPEECH_THRESHOLD = 0.015;
const SILENCE_MS_TO_END_TURN = 900;
const MIN_MS_BETWEEN_END_TURN = 1200;

export default function App() {
  const [isSessionActive, setIsSessionActive] = useState(false);
  const [status, setStatus] = useState("Ready");
  const [mode, setMode] = useState("idle"); // idle | listening | processing | speaking
  const [messages, setMessages] = useState([]);

  const wsRef = useRef(null);

  const audioContextRef = useRef(null);
  const streamRef = useRef(null);
  const sourceNodeRef = useRef(null);
  const processorRef = useRef(null);

  const playContextRef = useRef(null);

  const speakingRef = useRef(false);
  const lastVoiceMsRef = useRef(0);
  const lastEndTurnMsRef = useRef(0);

  const modeRef = useRef("idle");
  const isMountedRef = useRef(true);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  const addMessage = (role, content) => {
    setMessages((prev) => [...prev, { role, content }]);
  };

  const cleanup = async () => {
    try {
      if (sourceNodeRef.current) {
        sourceNodeRef.current.disconnect();
        sourceNodeRef.current = null;
      }
      if (processorRef.current) {
        processorRef.current.disconnect();
        processorRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (audioContextRef.current && audioContextRef.current.state !== "closed") {
        await audioContextRef.current.close();
      }
      audioContextRef.current = null;

      if (playContextRef.current && playContextRef.current.state !== "closed") {
        await playContextRef.current.close();
      }
      playContextRef.current = null;
    } catch (e) {
      console.warn("Cleanup error:", e);
    }
  };

  const stopSession = async () => {
    try {
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {}
        wsRef.current = null;
      }
      await cleanup();
    } finally {
      if (isMountedRef.current) {
        setIsSessionActive(false);
        setMode("idle");
        setStatus("Session ended");
      }
    }
  };

  const sendEndTurn = () => {
    // DO NOT send end_turn while assistant is speaking
    if (modeRef.current === "speaking") return;

    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;

    const now = Date.now();
    if (now - lastEndTurnMsRef.current < MIN_MS_BETWEEN_END_TURN) return;
    lastEndTurnMsRef.current = now;

    try {
      ws.send("end_turn");
      if (isMountedRef.current) {
        setMode("processing");
        setStatus("Processing your speech...");
      }
    } catch (e) {
      console.error("Failed to send end_turn:", e);
    }
  };

  const floatTo16BitPCM = (float32Array) => {
    const pcm = new Int16Array(float32Array.length);
    for (let i = 0; i < float32Array.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Array[i]));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return pcm;
  };

  const computeRMS = (float32Array) => {
    let sum = 0;
    for (let i = 0; i < float32Array.length; i++) {
      const v = float32Array[i];
      sum += v * v;
    }
    return Math.sqrt(sum / float32Array.length);
  };

  const startAudioStreaming = async (ws) => {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    streamRef.current = stream;

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const audioContext = new AudioContextClass({ sampleRate: 22050 });
    audioContextRef.current = audioContext;

    const source = audioContext.createMediaStreamSource(stream);
    sourceNodeRef.current = source;

    const processor = audioContext.createScriptProcessor(4096, 1, 1);
    processorRef.current = processor;

    lastVoiceMsRef.current = Date.now();
    speakingRef.current = false;

    processor.onaudioprocess = (e) => {
      if (!ws || ws.readyState !== WebSocket.OPEN) return;

      //DO NOT stream mic frames while assistant is speaking
       // if (modeRef.current === "speaking") {
        //speakingRef.current = false;
//return;
    // }

      const input = e.inputBuffer.getChannelData(0);
      const rms = computeRMS(input);
      const now = Date.now();

      const isSpeech = rms >= RMS_SPEECH_THRESHOLD;

      if (isSpeech) {
        lastVoiceMsRef.current = now;
        speakingRef.current = true;
        if (isMountedRef.current) {
          setMode("listening");
          setStatus("Listening to you...");
        }
      } else {
        if (speakingRef.current && now - lastVoiceMsRef.current >= SILENCE_MS_TO_END_TURN) {
          speakingRef.current = false;
          sendEndTurn();
        }
      }

      const pcm16 = floatTo16BitPCM(input);
      try {
        ws.send(pcm16.buffer);
      } catch {}
    };

    source.connect(processor);
    processor.connect(audioContext.destination);

    if (isMountedRef.current) {
      setMode("listening");
      setStatus("Listening to you...");
    }
  };

  const playWavArrayBuffer = async (arrayBuffer) => {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;

    let ctx = playContextRef.current;
    if (!ctx || ctx.state === "closed") {
      ctx = new AudioContextClass();
      playContextRef.current = ctx;
    }

    const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const src = ctx.createBufferSource();
    src.buffer = audioBuffer;
    src.connect(ctx.destination);

    return new Promise((resolve) => {
      src.onended = resolve;
      src.start();
    });
  };

  const startSession = async () => {
    try {
      setStatus("Connecting to agent...");
      setMode("processing");
      setIsSessionActive(true);
      setMessages([]);

      const ws = new WebSocket(WS_URL);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = async () => {
        if (!isMountedRef.current) return;
        setStatus("Connected! Starting microphone...");
        setMode("processing");
        try {
          await startAudioStreaming(ws);
        } catch (e) {
          console.error("Mic error:", e);
          setStatus("Microphone access denied");
          await stopSession();
        }
      };

      ws.onmessage = async (event) => {
        try {
          if (typeof event.data === "string") {
            const data = JSON.parse(event.data);
            if (data.event === "reply_ready") {
              if (data.message) addMessage("assistant", data.message);
              if (isMountedRef.current) {
                setMode("speaking");
                setStatus("Assistant speaking...");
              }
              return;
            }
          }

          if (event.data instanceof ArrayBuffer) {
            if (isMountedRef.current) {
              setMode("speaking");
              setStatus("Assistant speaking...");
            }
            await playWavArrayBuffer(event.data);
            if (isMountedRef.current) {
              setMode("listening");
              setStatus("Listening to you...");
            }
          }
        } catch (e) {
          console.error("onmessage error:", e);
        }
      };

      ws.onerror = async (err) => {
        console.error("WebSocket error:", err);
        if (!isMountedRef.current) return;
        setStatus("Connection error");
        await stopSession();
      };

      ws.onclose = async () => {
        await stopSession();
      };
    } catch (e) {
      console.error("startSession error:", e);
      setStatus("Failed to start session");
      await stopSession();
    }
  };

  const handleMainButtonClick = () => {
    if (!isSessionActive) startSession();
    else stopSession();
  };

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      stopSession();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="app">
      <div className="header">
        <h1>US Auto Care</h1>
        <p className="subtitle">Voice Agent - Real-time Streaming (Auto End Turn)</p>
      </div>

      <div className="main-content">
        <div className="status-card">
          <p className="status-text">{status}</p>
          <p className="mode-text">Mode: {mode}</p>
        </div>

        <button className="call-button" onClick={handleMainButtonClick}>
          {!isSessionActive ? "Start Call" : "End Call"}
        </button>

        <div className="conversation-container">
          <h3 className="conversation-title">Conversation</h3>
          <div className="messages-list">
            {messages.map((msg, idx) => (
              <div key={idx} className={`message ${msg.role}`}>
                <div className="message-content">{msg.content}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}