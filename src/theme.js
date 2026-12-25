try { const t = localStorage.getItem('knobs.theme'); if (t) document.documentElement.dataset.theme = t; } catch { /* storage blocked: follow the system */ }
