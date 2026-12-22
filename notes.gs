// Lưu ghi chú rủi ro của tray_preview.html ngay trong Apps Script (Script Properties).
// Triển khai > Ứng dụng web, thực thi: Tôi, quyền truy cập: Bất kỳ ai.
// shortcut: ai có link cũng ghi được, thêm mật khẩu chung nếu bị ghi bậy.
// shortcut: kho chứa tối đa 500 KB, chuyển sang Google Sheet khi báo đầy.

// Bản mới nhất của từng vỉ: {vỉ: {time, name, text}}
function doGet() {
  const all = PropertiesService.getScriptProperties().getProperties(), notes = {};
  for (const k in all) if (!k.includes('~')) notes[k] = JSON.parse(all[k]);
  return ContentService.createTextOutput(JSON.stringify(notes)).setMimeType(ContentService.MimeType.JSON);
}

// Giữ thêm 2 bản cũ ở "vỉ~1" (gần nhất) và "vỉ~2"; xem trong Cài đặt dự án > Thuộc tính tập lệnh.
function doPost(e) {
  const { key, name, text } = JSON.parse(e.postData.contents);
  if (!/^[\w-]{1,60}$/.test(key) || typeof name !== 'string' || name.length > 60 ||
      typeof text !== 'string' || text.length > 2000) throw new Error('Dữ liệu không hợp lệ');
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    const props = PropertiesService.getScriptProperties(), save = {};
    const last = props.getProperty(key), older = props.getProperty(key + '~1');
    if (older) save[key + '~2'] = older;
    if (last) save[key + '~1'] = last;
    save[key] = JSON.stringify({ time: new Date().toISOString(), name, text });
    props.setProperties(save);
  } finally {
    lock.releaseLock();
  }
  return doGet();
}
