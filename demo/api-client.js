/* Cliente de inferencia: sin almacenamiento ni registro de datos clínicos. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.LabDiabetesApi = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const categories = ['AR', 'MR', 'BR'];

  class ApiError extends Error {
    constructor(code, message, fields = [], types = []) {
      super(message);
      this.code = code;
      this.fields = fields;
      this.types = types;
    }
  }

  const isTextList = value => Array.isArray(value) && value.every(item => typeof item === 'string' && item);
  const isoWithOffset = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?[+-]\d{2}:\d{2}$/;

  function validateResponse(data) {
    const probabilities = data?.probabilidades;
    if (data?.estado_procesamiento !== 'exitoso' || !categories.includes(data.categoria)
        || typeof data.version_modelo !== 'string' || !data.version_modelo
        || typeof data.fecha_estimacion !== 'string' || !isoWithOffset.test(data.fecha_estimacion)
        || !isTextList(data.variables_imputadas) || !isTextList(data.variables_fuera_de_rango)
        || !isTextList(data.advertencias)
        || data.advertencias.length < 1 + (data.variables_imputadas.length > 0 ? 1 : 0)
          + data.variables_fuera_de_rango.length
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
            let types = [];
            let apiMessage = '';
            try {
              const error = await response.json();
              if (Array.isArray(error.detalles)) {
                fields = error.detalles.map(d => d.campo).filter(x => typeof x === 'string');
                types = error.detalles.map(d => d.tipo).filter(x => typeof x === 'string');
              }
              if (typeof error.error === 'string') apiMessage = error.error;
            } catch (_) { /* No mostrar el cuerpo recibido. */ }
            // Mensaje exacto de la API ("error"); nombra la prueba, nunca el valor enviado.
            throw new ApiError('validation', apiMessage || 'La API rechazó los datos.', fields, types);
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
