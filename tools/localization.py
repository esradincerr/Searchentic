"""Turkish version of every text the application itself writes about a research run.

The LLM writes the research content in the report language (see agents/language.py). The rest,
i.e. labels, explanations, agent summaries and warnings, comes from our own code in English:

  1. t(text, language)           fixed UI text, looked up by its English original;
  2. translate_message(text, ..) sentences built by the code ("Planned 3 subtopics, ...");
  3. localize_snapshot(snapshot) a copy of a stored session with all such sentences translated.

Records are stored in English (logs and old sessions stay consistent) and translated only when
they are shown or exported, so sessions saved before this module existed are covered as well.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from models.session import ResearchSnapshot

# ---------------------------------------------------------------------------
# 1. Fixed texts
# ---------------------------------------------------------------------------

TURKISH: dict[str, str] = {
    # Page, tabs and status
    "Research": "Araştırma",
    "Research results": "Araştırma sonuçları",
    "Report": "Rapor",
    "Findings": "Bulgular",
    "Sources": "Kaynaklar",
    "Quality": "Kalite",
    "Agents": "Ajanlar",
    "Export": "Dışa aktar",
    "Why this?": "Neden var?",
    "Completed": "Tamamlandı",
    "Failed": "Başarısız",
    "Running": "Çalışıyor",
    "Running / interrupted": "Çalışıyor / yarıda kaldı",
    "Pending": "Bekliyor",
    "Skipped": "Atlandı",
    "completed": "tamamlandı",
    "failed": "başarısız",
    "running": "çalışıyor",
    "pending": "bekliyor",
    "skipped": "atlandı",
    "quick": "hızlı",
    "standard": "standart",
    "deep": "derin",
    "Quick mode": "Hızlı mod",
    "Standard mode": "Standart mod",
    "Deep mode": "Derin mod",
    # Header
    "Citations structurally valid": "Atıflar yapısal olarak geçerli",
    "Citation issues detected": "Atıf sorunları tespit edildi",
    "Demo data (mock providers)": "Demo verisi (sahte sağlayıcılar)",
    "System A: single agent": "Sistem A: tek ajan",
    "Question": "Soru",
    "Web sources": "Web kaynakları",
    "Academic papers": "Akademik makaleler",
    "Evidence excerpts": "Kanıt alıntıları",
    "Refinements": "İyileştirme turları",
    "Duration": "Süre",
    "Critic score": "Eleştirmen puanı",
    "n/a": "yok",
    "arXiv, abstract level": "arXiv, özet düzeyinde",
    "linked to sources": "kaynaklara bağlı",
    "requested by Critic": "Eleştirmenin isteğiyle",
    "API calls": "API çağrısı",
    "heuristic, out of 100": "sezgisel, 100 üzerinden",
    "This session was produced with mock providers. Sources and findings are synthetic "
    "and must not be cited as research.":
        "Bu oturum sahte (mock) sağlayıcılarla üretildi. Kaynaklar ve bulgular yapaydır; "
        "araştırma olarak atıf yapılamaz.",
    "The research failed.": "Araştırma başarısız oldu.",
    "No error details were recorded.": "Hata ayrıntısı kaydedilmemiş.",
    "This is a configuration problem: open **Settings**, use **Test connection** and "
    "**List available models**, then pick a model your API key can use.":
        "Bu bir yapılandırma sorunu: **Settings** sayfasını açın, **Test connection** ve "
        "**List available models** düğmelerini kullanın, sonra API anahtarınızın erişebildiği bir model seçin.",
    "The LLM provider's usage quota is used up (free-tier keys have a small daily request "
    "limit per model; one multi-agent run makes about 6-8 requests). Wait for the reset "
    "shown above, pick another model in **Settings** (each model has its own quota), or "
    "enable billing for your API key.":
        "LLM sağlayıcısının kullanım kotası doldu (ücretsiz anahtarlarda model başına günlük istek sınırı "
        "düşüktür; çok ajanlı bir araştırma yaklaşık 6-8 istek yapar). Yukarıda yazan sıfırlanmayı bekleyin, "
        "**Settings** sayfasından başka bir model seçin (her modelin kotası ayrıdır) veya API anahtarınız için "
        "faturalandırmayı açın.",
    "Warnings and errors": "Uyarılar ve hatalar",
    # Report and Findings tabs
    "The final answer. Every [n] is a link to the source it came from, so any sentence can be checked.":
        "Nihai yanıt. Her [n], bilginin geldiği kaynağa giden bir bağlantıdır; böylece her cümle kontrol edilebilir.",
    "No report was generated for this session. See warnings above.":
        "Bu oturum için rapor üretilmedi. Yukarıdaki uyarılara bakın.",
    "The short version: the main findings, where sources disagree, and what the evidence could not answer.":
        "Kısa özet: temel bulgular, kaynakların ayrıştığı noktalar ve kanıtların yanıtlayamadığı sorular.",
    "No findings available.": "Gösterilecek bulgu yok.",
    "Executive summary": "Yönetici özeti",
    "Key findings": "Temel bulgular",
    "None reported.": "Bildirilmedi.",
    "Contradictory findings": "Çelişkili bulgular",
    "No contradictions were identified in the retrieved evidence.": "Toplanan kanıtlarda çelişki tespit edilmedi.",
    "Limitations and research gaps": "Sınırlamalar ve araştırma boşlukları",
    "Unresolved Critic issues": "Eleştirmenin çözülmeyen notları",
    "Missing subtopic": "Eksik alt konu",
    "Unsupported claim": "Desteklenmeyen iddia",
    "vs": "↔",
    # Sources tab
    "Everything the agents read, with the exact excerpts used as evidence. Missing authors or dates stay "
    "unknown instead of being invented.":
        "Ajanların okuduğu tüm kaynaklar ve kanıt olarak kullanılan bilgiler. Yabancı kaynaklardaki bilgiler "
        "Türkçe aktarılır, kaynak adları özgün hâliyle kalır. Eksik yazar veya tarih uydurulmaz, bilinmiyor olarak gösterilir.",
    "No sources were retrieved for this session.": "Bu oturumda kaynak bulunamadı.",
    "Show": "Göster",
    "All": "Tümü",
    "Web": "Web",
    "Academic": "Akademik",
    "domain": "alan adı",
    "published": "yayın tarihi",
    "author": "yazar",
    "relevance": "ilgililik",
    "unknown": "bilinmiyor",
    "authors unknown": "yazarlar bilinmiyor",
    "year unknown": "yıl bilinmiyor",
    "access": "erişim",
    "preprint (not necessarily peer-reviewed)": "ön baskı (hakem değerlendirmesinden geçmemiş olabilir)",
    "Abstract.": "Özet.",
    "Original abstract": "Makalenin özgün özeti",
    "Extracted evidence.": "Çıkarılan kanıt.",
    "subtopic": "alt konu",
    "confidence": "güven",
    "original-language excerpt (could not be translated)": "özgün dilinde alıntı (çevrilemedi)",
    "web": "web",
    "news": "haber",
    "documentation": "dokümantasyon",
    "government": "kamu kurumu",
    "academic_web": "akademik web",
    "academic_paper": "akademik makale",
    "preprint": "ön baskı",
    "abstract": "özet",
    "full_text": "tam metin",
    "search result": "arama sonucu",
    # Quality tab
    "Two kinds of checks: the Critic's judgment (an AI opinion, a heuristic score) and citation checks done by code (facts).":
        "İki tür kontrol: Eleştirmenin değerlendirmesi (yapay zekâ görüşü, sezgisel puan) ve kodun yaptığı atıf "
        "kontrolleri (kesin sonuç).",
    "Critic scores are heuristic LLM assessments. Citation checks below are deterministic "
    "and verify structure (IDs, numbers, stored metadata), not factual accuracy.":
        "Eleştirmen puanları LLM'in sezgisel değerlendirmeleridir. Atıf kontrolleri ise deterministiktir ve "
        "yapıyı (kimlikler, numaralar, kayıtlı kaynak bilgileri) doğrular, bilginin doğruluğunu değil.",
    "Critic assessment (heuristic)": "Eleştirmen değerlendirmesi (sezgisel)",
    "Topic coverage": "Konu kapsamı",
    "Evidence support": "Kanıt desteği",
    "Source diversity": "Kaynak çeşitliliği",
    "Approved": "Onaylandı",
    "Yes": "Evet",
    "No": "Hayır",
    "No Critic assessment recorded.": "Kayıtlı Eleştirmen değerlendirmesi yok.",
    "Citation validation (deterministic)": "Atıf doğrulaması (deterministik)",
    "No report to validate.": "Doğrulanacak rapor yok.",
    "Citations are structurally valid.": "Atıflar yapısal olarak geçerli.",
    "Citation problems found.": "Atıf sorunları bulundu.",
    "Cited numbers": "Atıf yapılan numaralar",
    "none": "yok",
    "Lexical subtopic coverage (TF-IDF cosine)": "Alt konuların sözcüksel kapsamı (TF-IDF kosinüs)",
    "Best cosine similarity between each planned subtopic and the collected sources/evidence. "
    "It measures word overlap only (synonyms score low), so it is a signal, not a verdict.":
        "Planlanan her alt konu ile toplanan kaynaklar ve kanıtlar arasındaki en yüksek kosinüs benzerliği. "
        "Yalnızca ortak sözcükleri ölçer (eş anlamlılar düşük puan alır); kesin sonuç değil, bir işarettir.",
    "cosine": "kosinüs",
    "TF-IDF cosine similarity": "TF-IDF kosinüs benzerliği",
    "Near-duplicate sources (cosine ≥ 0.9)": "Neredeyse aynı kaynaklar (kosinüs ≥ 0,9)",
    "Critic iteration": "Eleştirmen turu",
    "Overall score (heuristic)": "Genel puan (sezgisel)",
    "Iteration": "Tur",
    "heuristic": "sezgisel",
    # Agents tab and live panel
    "Proof of teamwork: which agent did what and how long it took. Web and Academic bars overlap because they "
    "run in parallel.":
        "Ekip çalışmasının kanıtı: hangi ajan ne yaptı ve ne kadar sürdü. Web ve Akademik çubukları çakışır, "
        "çünkü bu iki ajan aynı anda çalışır.",
    "Planner": "Planlayıcı",
    "Web Research": "Web Araştırma",
    "Academic Research": "Akademik Araştırma",
    "Analysis": "Analiz",
    "Critic": "Eleştirmen",
    "Writer": "Yazar",
    "Single Agent": "Tek Ajan",
    "splits the question": "soruyu böler",
    "searches the web": "web'de arar",
    "searches arXiv": "arXiv'de arar",
    "synthesizes evidence": "kanıtları birleştirir",
    "checks quality": "kaliteyi denetler",
    "writes the report": "raporu yazar",
    "Agent": "Ajan",
    "Waiting for upstream agents.": "Önceki ajanlar bekleniyor.",
    "Academic search disabled for this run.": "Bu araştırmada akademik arama kapalı.",
    "Working...": "Çalışıyor...",
    "Research finished": "Araştırma tamamlandı",
    "waiting": "bekliyor",
    "iteration": "tur",
    "source(s)": "kaynak",
    "runs": "çalıştırma",
    "agents done": "ajan tamamlandı",
    "started": "başladı",
    "finished": "bitti",
    "Execution log (live workflow events)": "Çalışma günlüğü (canlı iş akışı olayları)",
    "No events yet.": "Henüz olay yok.",
    "Execution timeline": "Çalışma zaman çizelgesi",
    "Seconds since research start": "Araştırmanın başından beri geçen saniye",
    "start": "başlangıç",
    "duration": "süre",
    "agent": "ajan",
    "status": "durum",
    "duration (s)": "süre (sn)",
    "sources": "kaynak",
    "tokens": "token",
    "summary": "özet",
    "API usage": "API kullanımı",
    "LLM calls": "LLM çağrısı",
    "web searches": "web araması",
    "academic searches": "akademik arama",
    "not reported by provider": "sağlayıcı bildirmedi",
    "estimated cost": "tahmini maliyet",
    "Agent activity": "Ajan etkinliği",
    "Stop research": "Araştırmayı durdur",
    "Stops now; sources found so far are kept, but no report is written.":
        "Hemen durdurur; o ana kadar bulunan kaynaklar saklanır, ancak rapor yazılmaz.",
    "Continue research": "Araştırmaya devam et",
    "Continues with the first unfinished agent; finished agents do not run again.":
        "İlk yarım kalan ajandan devam eder; işini bitiren ajanlar yeniden çalışmaz.",
    "This research can no longer be continued.": "Bu araştırmaya artık devam edilemez.",
    "Research stopped.": "Araştırma durduruldu.",
    "Stopped": "Durduruldu",
    "Research stopped by the user before the report was written.":
        "Araştırma, rapor yazılmadan önce kullanıcı tarafından durduruldu.",
    "You stopped this research before the report was written. The sources and evidence collected "
    "until then are in the tabs below.":
        "Bu araştırmayı rapor yazılmadan önce durdurdunuz. O ana kadar toplanan kaynaklar ve kanıtlar aşağıdaki "
        "sekmelerde.",
    "No report: this research was stopped before the Writer started.":
        "Rapor yok: bu araştırma, rapor tamamlanmadan durduruldu.",
    "Agents are working...": "Ajanlar çalışıyor...",
    "Research finished.": "Araştırma tamamlandı.",
    "Research failed - see the error below.": "Araştırma başarısız oldu, aşağıdaki hataya bakın.",
    # Export tab
    "Take the report with you: PDF to read or submit, Markdown to edit, JSON for further analysis.":
        "Raporu yanınıza alın: okumak veya teslim etmek için PDF, düzenlemek için Markdown, ileri analiz için JSON.",
    "Exports are available once a report has been generated.": "Dışa aktarma, rapor oluşturulduktan sonra kullanılabilir.",
    "Download PDF report": "PDF raporu indir",
    "Download Markdown": "Markdown indir",
    "Download JSON (structured data)": "JSON indir (yapılandırılmış veri)",
    "JSON contains sources, evidence, agent metrics and quality data. API keys are never included.":
        "JSON; kaynakları, kanıtları, ajan ölçümlerini ve kalite verilerini içerir. API anahtarları asla eklenmez.",
    # Claim categories
    "directly supported": "doğrudan destekleniyor",
    "interpretation": "yorum",
    "inference": "çıkarım",
    "contradictory": "çelişkili",
    "insufficient evidence": "yetersiz kanıt",
    # Fixed sentences written by the agents' own code
    "Planning failed.": "Planlama başarısız oldu.",
    "Analysis failed.": "Analiz başarısız oldu.",
    "Report generation failed.": "Rapor oluşturulamadı.",
    "Single-agent research failed.": "Tek ajanlı araştırma başarısız oldu.",
    "No web search queries provided.": "Web arama sorgusu verilmedi.",
    "Academic research disabled or no academic queries provided.":
        "Akademik araştırma kapalı veya akademik sorgu verilmedi.",
    "Critic evaluation failed; routing to writer with fallback warning.":
        "Eleştirmen değerlendirmesi başarısız oldu; uyarıyla birlikte Yazar ajanına geçildi.",
    "Critic evaluation encountered an error; inspect report limitations.":
        "Eleştirmen değerlendirmesinde hata oluştu; raporun sınırlamalar bölümünü inceleyin.",
    "Produced insufficient-evidence analysis (0 sources available).":
        "Yetersiz kanıt analizi üretildi (kullanılabilir kaynak yok).",
    "Generated insufficient-evidence report (0 sources available).":
        "Yetersiz kanıt raporu üretildi (kullanılabilir kaynak yok).",
    "Insufficient evidence: no web or academic sources were retrieved.":
        "Yetersiz kanıt: web veya akademik kaynak bulunamadı.",
    "Insufficient evidence retrieved for this subtopic.": "Bu alt konu için yeterli kanıt bulunamadı.",
    "No supporting sources available.": "Destekleyici kaynak yok.",
    "Zero verified sources retrieved from search providers.": "Arama sağlayıcılarından doğrulanmış kaynak alınamadı.",
    "Insufficient retrieved evidence to establish factual conclusions.":
        "Toplanan kanıtlar olgusal sonuç çıkarmak için yetersiz.",
    "External search returned zero registered sources or encountered provider errors.":
        "Dış arama hiç kaynak döndürmedi veya sağlayıcı hatası oluştu.",
    "API call budget reached during web research.": "Web araştırması sırasında API çağrı bütçesi doldu.",
    "API call budget reached during academic research.": "Akademik araştırma sırasında API çağrı bütçesi doldu.",
    "Workflow finished without producing a final report.": "İş akışı nihai rapor üretmeden tamamlandı.",
    "Report assembled from the Analysis Agent's synthesis because the Writer LLM call failed (fallback report).":
        "Yazar ajanının LLM çağrısı başarısız olduğu için rapor, Analiz ajanının sentezinden derlendi (yedek rapor).",
    "Report contains a bibliography but no inline [n] citations were detected.":
        "Raporda kaynakça var ancak metin içinde [n] atıfı bulunamadı.",
}

_HEADINGS: dict[str, str] = {
    "title": "Başlık",
    "executive summary": "Yönetici Özeti",
    "introduction": "Giriş",
    "background": "Arka Plan",
    "research methodology": "Araştırma Yöntemi",
    "methodology": "Yöntem",
    "key findings": "Temel Bulgular",
    "findings": "Bulgular",
    "detailed analysis": "Ayrıntılı Analiz",
    "analysis": "Analiz",
    "comparative analysis": "Karşılaştırmalı Analiz",
    "advantages and disadvantages": "Avantajlar ve Dezavantajlar",
    "contradictory findings": "Çelişkili Bulgular",
    "evidence-linked claims": "Kanıta Dayalı İddialar",
    "discussion": "Tartışma",
    "recommendations": "Öneriler",
    "limitations": "Sınırlamalar",
    "limitations and research gaps": "Sınırlamalar ve Araştırma Boşlukları",
    "conclusion": "Sonuç",
    "conclusions": "Sonuçlar",
    "references": "Kaynakça",
}


def t(text: str, language: str = "en") -> str:
    """Fixed UI text in ``language`` (the English original is the key)."""
    return TURKISH.get(text, text) if language == "tr" else text


def localize_heading(heading: str, language: str) -> str:
    """Translate a standard report section heading; other headings stay as the model wrote them."""
    if language != "tr":
        return heading
    match = re.match(r"^(\s*\d+[.)]\s*)?(.*?)\s*$", heading)
    prefix, name = (match.group(1) or ""), match.group(2)
    return prefix + _HEADINGS[name.lower()] if name.lower() in _HEADINGS else heading


# ---------------------------------------------------------------------------
# 2. Sentences built by the code
# ---------------------------------------------------------------------------


def _yes_no(value: str) -> str:
    return "evet" if value == "True" else "hayır"


# (English pattern, Turkish template or function); every match inside a text is replaced
_PATTERNS: list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]] = [
    (re.compile(pattern), replacement)
    for pattern, replacement in [
        # current task
        (r"Planning research strategy for '(.*)'", r"'\1' için araştırma stratejisi planlanıyor"),
        (r"Executing (\d+) web search queries \(iteration (\d+)\)", r"\1 web arama sorgusu çalıştırılıyor (tur \2)"),
        (r"Executing (\d+) academic search queries \(iteration (\d+)\)", r"\1 akademik arama sorgusu çalıştırılıyor (tur \2)"),
        (r"Synthesizing (\d+) web and (\d+) academic sources", r"\1 web ve \2 akademik kaynak birleştiriliyor"),
        (r"Evaluating research sufficiency \(iteration (\d+), retry (\d+)/(\d+)\)",
         r"Araştırmanın yeterliliği değerlendiriliyor (tur \1, ek tur \2/\3)"),
        (r"Writing final research report in (?:tr|en)", "Nihai araştırma raporu Türkçe yazılıyor"),
        (r"Researching '(.*)' alone", r"'\1' tek ajanla araştırılıyor"),
        # output summaries
        (r"Planned (\d+) subtopics, (\d+) web queries, and (\d+) academic queries\.",
         r"\1 alt konu, \2 web sorgusu ve \3 akademik sorgu planlandı."),
        (r"Executed (\d+) web search call\(s\) and registered (\d+) unique source\(s\)\.",
         r"\1 web araması yapıldı ve \2 benzersiz kaynak kaydedildi."),
        (r"Executed (\d+) academic search call\(s\) and registered (\d+) unique publication\(s\)\.",
         r"\1 akademik arama yapıldı ve \2 benzersiz yayın kaydedildi."),
        (r"Excluded (\d+) off-topic source\(s\): ", r"Konu dışı \1 kaynak elendi: "),
        (r"' and (\d+) more\.", r"' ve \1 kaynak daha."),
        (r"Synthesized (\d+) subtopic\(s\), (\d+) claim\(s\), and (\d+) contradiction\(s\)\.",
         r"\1 alt konu, \2 iddia ve \3 çelişki birleştirildi."),
        (r"Heuristic score=([\d.]+)/100, approved=(True|False), refine=(True|False)\.",
         lambda m: f"Sezgisel puan: {m[1]}/100, onay: {_yes_no(m[2])}, ek araştırma: {_yes_no(m[3])}."),
        (r"Generated report '(.*)' with (\d+) reference\(s\); citations_valid=(True|False)\.",
         lambda m: f"'{m[1]}' raporu {m[2]} kaynakla oluşturuldu; atıflar geçerli: {_yes_no(m[3])}."),
        (r"LLM unavailable for writing; assembled the report from the Analysis Agent's synthesis with "
         r"(\d+) reference\(s\)\.",
         r"Yazım için LLM kullanılamadı; rapor, Analiz ajanının sentezinden \1 kaynakla derlendi."),
        (r"Planned (\d+) subtopics, collected (\d+) source\(s\), wrote report with citations_valid=(True|False)\.",
         lambda m: f"{m[1]} alt konu planlandı, {m[2]} kaynak toplandı, rapor yazıldı; atıflar geçerli: {_yes_no(m[3])}."),
        (r"Research finished with status '(\w+)'\.", lambda m: f"Araştırma bitti, durum: {t(m[1], 'tr')}."),
        # Critic and report limitations
        (r"\[Stopped refinement: retry or resource budget reached \((\d+)/(\d+)\)\. Proceeding with available evidence\.\]",
         r"[İyileştirme durduruldu: ek tur veya kaynak bütçesi doldu (\1/\2). Eldeki kanıtlarla devam edildi.]"),
        (r"Subtopic with limited coverage: ", "Sınırlı kapsanan alt konu: "),
        (r"Critic note \(heuristic\): ", "Eleştirmen notu (sezgisel): "),
        (r"CriticAgent error fallback: ", "Eleştirmen ajanı hatası, varsayılan değerlendirme kullanıldı: "),
        (r"\[Flagged: no valid registered source IDs\]", "[İşaretlendi: geçerli kayıtlı kaynak kimliği yok]"),
        # citation warnings
        (r"Unreferenced bibliography entries present: (\[.*?\])\.", r"Kaynakçada olup metinde atıf yapılmayan kaynaklar: \1."),
        (r"Invalid inline citation numbers with no bibliography entry: (\[.*?\])\.",
         r"Kaynakçada karşılığı olmayan atıf numaraları: \1."),
        (r"References to unregistered source IDs: (\[.*?\])\.", r"Kayıtlı olmayan kaynak kimliklerine atıf: \1."),
        (r"Bibliography entries do not match stored source metadata: (\[.*?\])\.",
         r"Kayıtlı kaynak bilgileriyle eşleşmeyen kaynakça girdileri: \1."),
        (r"Duplicate bibliography citation numbers: (\[.*?\])\.", r"Yinelenen kaynakça numaraları: \1."),
        # errors (the provider's own raw message stays as received)
        (r"LLM fallback: (\S+) unavailable \((\w+)\); switched to (\S+)\.",
         r"LLM yedeği: \1 kullanılamadı (\2); \3 modeline geçildi."),
        (r"Web search failed for '(.*?)': ", r"'\1' için web araması başarısız oldu: "),
        (r"Academic search failed for '(.*?)': ", r"'\1' için akademik arama başarısız oldu: "),
        (r"\bPlannerAgent error: ", "Planlayıcı ajanı hatası: "),
        (r"\bAnalysisAgent error: ", "Analiz ajanı hatası: "),
        (r"\bCriticAgent error: ", "Eleştirmen ajanı hatası: "),
        (r"\bWriterAgent error: ", "Yazar ajanı hatası: "),
        (r"\bSingleResearchAgent error: ", "Tek ajan hatası: "),
        (r"Workflow execution failed: ", "İş akışı başarısız oldu: "),
        (r"Persistence error: research session could not be saved \((.*)\)\.",
         r"Kayıt hatası: araştırma oturumu kaydedilemedi (\1)."),
        (r"(\S+) rejected the request for model '(.*?)'\. Check LLM_MODEL and the API key in \.env "
         r"\(or the model in Settings\)\.",
         r"\1, '\2' modeli için isteği reddetti. .env dosyasındaki LLM_MODEL ve API anahtarını (veya Settings'teki "
         r"modeli) kontrol edin."),
        (r"(\S+) quota exhausted for model '(.*?)'\.", r"\1 kotası '\2' modeli için doldu."),
        (r" It resets in (.*?)\. Options", r" \1 sonra sıfırlanır. Options"),
        (r"Options: wait for the reset, choose another model in Settings \(quotas are counted per model\), "
         r"enable billing for the API key, or switch provider\.",
         "Seçenekler: sıfırlanmayı bekleyin, Settings'ten başka bir model seçin (kota model başınadır), API "
         "anahtarı için faturalandırmayı açın veya sağlayıcıyı değiştirin."),
        (r"Provider response: ", "Sağlayıcı yanıtı: "),
        (r"(\S+) rate limit exceeded: ", r"\1 istek sınırı aşıldı: "),
        (r"(\S+) (?:request|search) timed out: ", r"\1 isteği zaman aşımına uğradı: "),
        (r"(\S+) invocation failed: ", r"\1 çağrısı başarısız oldu: "),
        (r"(Tavily|arXiv|OpenAlex) search failed: ", r"\1 araması başarısız oldu: "),
        (r"arXiv rate limit error: ", "arXiv istek sınırı hatası: "),
        (r"arXiv timeout: ", "arXiv zaman aşımı: "),
        (r"Failed to validate structured output for (\w+): ", r"\1 için yapılandırılmış çıktı doğrulanamadı: "),
        (r"(\w[\w ]*) API key is not configured\. Set ([\w ]+) in \.env\.",
         r"\1 API anahtarı ayarlanmamış. .env dosyasına \2 değerini ekleyin."),
    ]
]


def translate_message(text: str, language: str) -> str:
    """Translate a sentence written by our own code; unknown text is returned unchanged."""
    if language != "tr" or not text:
        return text
    if text in TURKISH:
        return TURKISH[text]
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# ---------------------------------------------------------------------------
# 3. Whole session
# ---------------------------------------------------------------------------


def _localize_markdown(markdown: str) -> str:
    """Translate standard headings and the list items our code added to the report."""
    lines: list[str] = []
    for line in markdown.splitlines():
        if line.startswith("## "):
            line = "## " + localize_heading(line[3:], "tr")
        elif line.startswith("- "):
            line = "- " + translate_message(line[2:], "tr")
        lines.append(line)
    return "\n".join(lines) + ("\n" if markdown.endswith("\n") else "")


def localize_snapshot(snapshot: ResearchSnapshot) -> ResearchSnapshot:
    """Copy of the session in which all text written by our code is in the report language.

    Research content written by the LLM, source titles and stored data are not changed.
    """
    if snapshot.language.value != "tr":
        return snapshot

    def msg(text: str | None) -> str | None:
        return translate_message(text, "tr") if text else text

    def many(items: list[str]) -> list[str]:
        return [translate_message(item, "tr") for item in items]

    def feedback(item):
        if item is None:
            return None
        return item.model_copy(update={
            "rationale": msg(item.rationale),
            "recommended_improvements": many(item.recommended_improvements),
        })

    update: dict = {
        "error_logs": many(snapshot.error_logs),
        "agent_executions": [
            rec.model_copy(update={
                "current_task": msg(rec.current_task),
                "output_summary": msg(rec.output_summary),
                "error_message": msg(rec.error_message),
            })
            for rec in snapshot.agent_executions
        ],
        "iterations": [it.model_copy(update={"feedback": feedback(it.feedback)}) for it in snapshot.iterations],
    }
    if snapshot.analysis is not None:
        a = snapshot.analysis
        update["analysis"] = a.model_copy(update={
            "overall_synthesis": msg(a.overall_synthesis),
            "risks_and_limitations": many(a.risks_and_limitations),
            "unsupported_claims": many(a.unsupported_claims),
            "subtopic_analyses": [
                s.model_copy(update={"synthesis": msg(s.synthesis), "gaps": many(s.gaps)}) for s in a.subtopic_analyses
            ],
            "claims": [
                c.model_copy(update={"claim_text": msg(c.claim_text), "notes": msg(c.notes)}) for c in a.claims
            ],
        })
    if snapshot.report is not None:
        r = snapshot.report
        validation = r.citation_validation
        update["report"] = r.model_copy(update={
            "sections": [s.model_copy(update={"heading": localize_heading(s.heading, "tr")}) for s in r.sections],
            "limitations": many(r.limitations),
            "markdown_content": _localize_markdown(r.markdown_content),
            "citation_validation": (
                validation.model_copy(update={"warnings": many(validation.warnings)}) if validation else None
            ),
        })
    return snapshot.model_copy(update=update)
