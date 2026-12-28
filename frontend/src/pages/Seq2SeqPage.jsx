import React, { useState } from "react";
import { FileText, Loader2 } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function Seq2SeqPage() {
  const { showToast } = useToast();
  const [passage, setPassage] = useState(
    "The internal capsule (also referred to as the subcortical white matter tract) belongs to the Nervous System. Anatomically, it passes between the thalamus and caudate nucleus medially and the lentiform nucleus laterally. Its primary role is that it carries dense ascending sensory and descending corticospinal motor fibers between the cortex and brainstem. Clinically, a small lacunar infarct in the posterior limb produces pure contralateral hemiparesis."
  );
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleSummarize = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      const { data } = await api.post("/module2/encoder-decoder/summarize", { passage });
      setResult(data);
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
          <FileText className="w-6 h-6 text-teal-600" /> Encoder-Decoder Revision Note Summarizer
        </h1>
        <p className="text-sm text-slate-500">
          Custom cross-attention PyTorch Seq2Seq Transformer condensing anatomy passages into revision notes.
        </p>
      </div>

      <form onSubmit={handleSummarize} className="card p-6 space-y-4">
        <label className="label-text">Anatomy Textbook Passage</label>
        <textarea
          rows={5}
          required
          value={passage}
          onChange={(e) => setPassage(e.target.value)}
          className="input-field"
        />
        <button type="submit" disabled={loading} className="btn-primary">
          {loading && <Loader2 className="w-4 h-4 animate-spin" />} Generate Revision Note
        </button>
      </form>

      {result && (
        <div className="card p-6 bg-navy-800 text-white space-y-2">
          <p className="text-xs font-bold uppercase tracking-wider text-teal-300">Revision Note Output</p>
          <p className="text-sm leading-relaxed">{result.revision_note}</p>
        </div>
      )}
    </div>
  );
}
