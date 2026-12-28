import React, { useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Loader2, Mic, Square, Upload } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function AudioVivaPage() {
  const { showToast } = useToast();
  const [question, setQuestion] = useState("Explain the function and relations of the mitral valve.");
  const [expected, setExpected] = useState("Prevents backflow from left ventricle into left atrium during systole; chordae tendineae and papillary muscles.");
  const [file, setFile] = useState(null);
  const [recording, setRecording] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      mr.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        setFile(new File([blob], "viva_recording.webm", { type: "audio/webm" }));
        stream.getTracks().forEach((t) => t.stop());
      };
      mr.start();
      mediaRecorderRef.current = mr;
      setRecording(true);
      showToast("Recording started. Speak your viva answer.", "info");
    } catch {
      showToast("Microphone permission unavailable. Upload an audio file instead.", "error");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && recording) {
      mediaRecorderRef.current.stop();
      setRecording(false);
      showToast("Recording saved and ready for grading.", "success");
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) {
      showToast("Please record an answer or upload an audio file.", "error");
      return;
    }
    setLoading(true);
    setResult(null);
    const formData = new FormData();
    formData.append("file", file);
    formData.append("question", question);
    formData.append("expected_answer", expected);
    try {
      const { data } = await api.post("/module1/audio", formData);
      setResult(data);
      showToast(`Audio graded: ${data.accuracy_score}%`, "success");
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
          <Mic className="w-6 h-6 text-teal-600" /> Spoken Audio Viva Assessment
        </h1>
        <p className="text-sm text-slate-500">
          Record your spoken answer or upload an audio clip for Gemini transcription and factual grading.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="card p-6 space-y-4">
        <div>
          <label className="label-text">Viva Question</label>
          <input
            type="text"
            required
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="input-field"
          />
        </div>
        <div>
          <label className="label-text">Expected Reference Points (optional)</label>
          <textarea
            rows={2}
            value={expected}
            onChange={(e) => setExpected(e.target.value)}
            className="input-field"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-2">
          {!recording ? (
            <button type="button" onClick={startRecording} className="btn-navy">
              <Mic className="w-4 h-4" /> Record Answer
            </button>
          ) : (
            <button type="button" onClick={stopRecording} className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-rose-600 text-white font-medium hover:bg-rose-700">
              <Square className="w-4 h-4" /> Stop Recording
            </button>
          )}

          <label className="btn-outline cursor-pointer">
            <Upload className="w-4 h-4" /> Upload Audio (.wav, .mp3, .m4a, .webm)
            <input
              type="file"
              accept="audio/*,.webm"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </label>
          {file && <span className="text-xs font-medium text-teal-700">Selected: {file.name}</span>}
        </div>

        <button type="submit" disabled={loading || !file} className="btn-primary">
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <CheckCircle2 className="w-4 h-4" />}
          Grade Spoken Answer
        </button>
      </form>

      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="card p-5 flex flex-col items-center justify-center bg-navy-800 text-white">
            <p className="text-xs uppercase tracking-wider text-teal-100">Accuracy Score</p>
            <p className="text-5xl font-bold mt-2">{result.accuracy_score}%</p>
            <p className="text-xs text-slate-300 mt-2 text-center">Graded on factual accuracy & terminology</p>
          </div>
          <div className="card p-5 lg:col-span-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2">Transcript</h3>
            <p className="text-sm text-navy-800 leading-relaxed">{result.transcript}</p>
          </div>
          <div className="card p-5 lg:col-span-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-amber-700 mb-2 flex items-center gap-1.5">
              <AlertTriangle className="w-4 h-4" /> Missing Points
            </h3>
            {(result.missing_points || []).length === 0 ? (
              <p className="text-sm text-emerald-700">No major missing concepts detected.</p>
            ) : (
              <ul className="list-disc pl-5 text-sm space-y-1 text-slate-700">
                {result.missing_points.map((m, i) => <li key={i}>{m}</li>)}
              </ul>
            )}
          </div>
          <div className="card p-5">
            <h3 className="text-xs font-bold uppercase tracking-wider text-rose-700 mb-2">Terminology Errors</h3>
            {(result.terminology_errors || []).length === 0 ? (
              <p className="text-sm text-emerald-700">Accurate anatomical terminology.</p>
            ) : (
              <ul className="list-disc pl-5 text-sm space-y-1 text-slate-700">
                {result.terminology_errors.map((t, i) => <li key={i}>{t}</li>)}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
