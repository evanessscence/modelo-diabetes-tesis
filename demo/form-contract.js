/* Contrato de entrada de LabDiabetes. No ejecuta estimaciones ni llamadas HTTP. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.LabDiabetesForm = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const fields = Object.freeze([
    { id: 'age', name: 'edad_anios', label: 'Edad', unit: 'años', integer: true },
    { id: 'gender', name: 'sexo', label: 'Sexo', choices: ['F', 'M'] },
    { id: 'fastingGlucose', name: 'glucemia_ayuno_mg_dl', label: 'Glucemia en ayunas', unit: 'mg/dL' },
    { id: 'hba1c', name: 'hba1c_porcentaje', label: 'HbA1c', unit: '%' },
    { id: 'insulin', name: 'insulina_ayuno_uU_ml', label: 'Insulina en ayunas', unit: 'µU/mL' },
    { id: 'cholesterol', name: 'colesterol_total_mg_dl', label: 'Colesterol total', unit: 'mg/dL' },
    { id: 'hdl', name: 'hdl_mg_dl', label: 'Colesterol HDL', unit: 'mg/dL' },
    { id: 'ldl', name: 'ldl_mg_dl', label: 'Colesterol LDL', unit: 'mg/dL' },
    { id: 'triglycerides', name: 'trigliceridos_mg_dl', label: 'Triglicéridos', unit: 'mg/dL' },
    { id: 'ptog2', name: 'ptog_2h_mg_dl', label: 'PTOG a las 2 horas', unit: 'mg/dL' },
  ].map(field => Object.freeze(field)));

  function collectValues(document) {
    return Object.fromEntries(fields.map(field => [field.id, document.getElementById(field.id).value]));
  }

  function buildPayload(values) {
    const payload = {};
    const errors = [];
    fields.forEach(field => {
      const raw = values[field.id];
      const empty = raw == null || (typeof raw === 'string' && raw.trim() === '');
      const error = (type, message) => errors.push({ id: field.id, field: field.name, label: field.label, type, message });
      if (empty) {
        error('required', 'Dato obligatorio');
        return;
      }
      if (typeof raw !== 'string') {
        error('type', 'El valor del formulario debe ser texto');
        return;
      }
      const value = raw.trim();
      if (field.choices) {
        if (!field.choices.includes(value)) error('choice', 'Selecciona Femenino o Masculino');
        else payload[field.name] = value;
        return;
      }
      const numericText = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
      const number = Number(value);
      if (!numericText.test(value) || !Number.isFinite(number)) {
        error('finite', 'Ingresa un número finito');
      } else if (field.integer && !Number.isInteger(number)) {
        error('integer', 'Ingresa años enteros');
      } else payload[field.name] = number;
    });
    return { payload: errors.length ? null : payload, errors };
  }

  return Object.freeze({ fields, collectValues, buildPayload });
});
