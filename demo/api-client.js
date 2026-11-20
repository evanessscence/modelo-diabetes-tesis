/* Cliente de inferencia: sin almacenamiento ni registro de datos clínicos. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.LabDiabetesApi = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const categories = ['AR', 'MR', 'BR'];

  class ApiError extends Error {
    constructor(code, message, fields = []) {
      super(message);
      this.code = code;
      this.fields = fields;
    }
  }

  function validateResponse(data) {
    const probabilities = data?.probabilidades;
    if (data?.estado_procesamiento !== 'exitoso' || !categories.includes(data.categoria)
        || typeof data.version_modelo !== 'string' || !data.version_modelo
        || !probabilities || Object.keys(probabilities).length !== 3
        || !categories.every(category => Number.isFinite(probabilities[category])
          && probabilities[category] >= 0 && probabilities[category] <= 1)
        || Math.abs(categories.reduce((sum, category) => sum + probabilities[category], 0) - 1) > 1e-6) {
      throw new ApiError('response', 'La API devolvió una respuesta inválida.');
    }
    return data;
  }

  class Client {
    constructor({ apiBaseUrl, timeoutMs = 10000, fetchImpl = (...args) => globalThis.fetch(...args), onState = () => {} }) {
      const url = new URL(apiBaseUrl);
      if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password
          || (url.pathname !== '/' && url.pathname !== '') || url.search || url.hash) {
        throw new Error('URL base de API inválida');
      }
      if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new Error('Timeout inválido');
      this.url = url.origin + '/estimar';
      this.timeoutMs = timeoutMs;
      this.fetchImpl = fetchImpl;
      this.onState = onState;
      this.revision = 0;
      this.pending = null;
    }

    invalidate() {
      this.revision += 1;
      if (this.pending) {
        clearTimeout(this.pending.timer);
        this.pending.controller.abort();
        this.pending.cancel();
        this.pending = null;
      }
      this.onState({ status: 'idle' });
    }

    async estimate(payload) {
      this.invalidate();
      const revision = this.revision;
      const controller = new AbortController();
      let cancel;
      const cancelled = new Promise((_, reject) => { cancel = () => reject(new ApiError('cancelled', 'Solicitud cancelada')); });
      let timer;
      const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => {
          reject(new ApiError('timeout', 'La API tardó demasiado en responder. Intenta nuevamente.'));
          controller.abort();
        }, this.timeoutMs);
      });
      this.pending = { controller, timer, cancel };
      this.onState({ status: 'loading' });
      const send = async () => {
        const response = await this.fetchImpl(this.url, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload), signal: controller.signal, credentials: 'omit',
        });
        if (!response.ok) {
          if ([400, 422].includes(response.status)) {
            let fields = [];
            try {
              const error = await response.json();
              if (Array.isArray(error.detalles)) fields = error.detalles.map(d => d.campo).filter(x => typeof x === 'string');
            } catch (_) { /* No mostrar el cuerpo recibido. */ }
            throw new ApiError('validation', 'La API rechazó los datos. Revisa los campos indicados.', fields);
          }
          throw new ApiError(response.status === 503 ? 'unavailable' : 'server',
            response.status === 503 ? 'El modelo no está disponible. Intenta nuevamente más tarde.' : 'La API no pudo completar la estimación.');
        }
        let data;
        try { data = await response.json(); }
        catch (_) { throw new ApiError('response', 'La API devolvió una respuesta inválida.'); }
        return validateResponse(data);
      };
      try {
        const data = await Promise.race([send(), timeout, cancelled]);
        if (revision !== this.revision) return null;
        this.onState({ status: 'success', data });
        return data;
      } catch (error) {
        if (revision !== this.revision) return null;
        this.onState({ status: 'error', error: error instanceof ApiError ? error
          : new ApiError('network', 'No se pudo conectar con la API. Comprueba que esté iniciada y su configuración local.') });
        return null;
      } finally {
        clearTimeout(timer);
        if (revision === this.revision) this.pending = null;
      }
    }
  }
  return { Client, ApiError, validateResponse };
});
