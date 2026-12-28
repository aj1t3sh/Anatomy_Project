import React, { useState } from "react";
import { Clock, Loader2, Upload, Video } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function VideoAnalyzerPage() {
  const { showToast } = useToast();
  const [topic, setTopic] = useState("Cardiac Anatomy Lecture");
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) {
      showToast("Select a lecture or dissection video first.", "error");
      return;
    }
    setLoading(true);
    setResult(null);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("topic", topic);
    try {
      const { data } = await api.post("/module1/video", fd);
      setResult(data);
      showToast("Video lecture analyzed with timestamped MCQs.", "success");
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
          <Video className="w-6 h-6 text-teal-600" /> Video Lecture Analyzer
        </h1>
        <p className="text-sm text-slate-500">
          Upload an anatomy lecture or dissection clip to generate a summary and timestamped MCQs.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="card p-6 space-y-4">
        <div>
          <label className="label-text">Lecture Topic</label>
          <input value={topic} onChange={(e) => setTopic(e.target.value)} className="input-field" />
        </div>
        <div className="flex items-center gap-3">
          <label className="btn-outline cursor-pointer">
            <Upload className="w-4 h-4" /> Choose Video (.mp4, .mov, .webm)
            <input
              type="file"
              accept="video/*"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </label>
          {file && <span className="text-xs text-teal-700 font-medium">{file.name}</span>}
        </div>
        <button type="submit" disabled={loading || !file} className="btn-primary">
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Video className="w-4 h-4" />}
          Analyze Video
        </button>
      </form>

      {result && (
        <div className="space-y-4">
          <div className="card p-5">
            <h2 className="text-sm font-bold uppercase tracking-wider text-teal-700 mb-2">Lecture Summary</h2>
            <p className="text-sm text-navy-800 leading-relaxed">{result.summary}</p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {(result.mcqs || []).map((mcq, idx) => (
              <div key={idx} className="card p-5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase text-slate-500">MCQ #{idx + 1}</span>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-semibold bg-teal-50 text-teal-700">
                    <Clock className="w-3 h-3" /> {mcq.timestamp}
                  </span>
                </div>
                <p className="text-sm font-semibold text-navy-800">{mcq.question}</p>
                <ul className="space-y-1.5 text-sm">
                  {(mcq.options || []).map((opt, oi) => (
                    <li
                      key={oi}
                      className={`px-3 py-1.5 rounded-lg border ${
                        opt === mcq.answer
                          ? "bg-emerald-50 border-emerald-300 text-emerald-800 font-medium"
                          : "bg-slate-50 border-slate-200 text-slate-700"
                      }`}
                    >
                      {opt}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
