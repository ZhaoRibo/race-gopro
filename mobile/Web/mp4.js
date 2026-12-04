// 只读取 MP4 索引和遥测块，4 GB 以上视频也无需复制进内存。
async function readTelemetry(file) {
  const read = async (start, length) => {
    if (!Number.isSafeInteger(start) || start < 0 || length < 0 || start + length > file.size)
      throw Error("MP4 索引越界");
    return new DataView(await file.slice(start, start + length).arrayBuffer());
  };
  const kind = (v, p) => String.fromCharCode(...[0, 1, 2, 3].map(i => v.getUint8(p + i)));
  function header(v, p, remaining) {
    let size = v.getUint32(p);
    const type = kind(v, p + 4);
    const head = size === 1 ? 16 : 8;
    if (size === 1) size = Number(v.getBigUint64(p + 8));
    if (!size) size = remaining;
    if (!Number.isSafeInteger(size) || size < head || size > remaining) throw Error("MP4 区块长度无效");
    return {size, type, head};
  }
  function children(v, start, end) {
    const boxes = [];
    for (let p = start; p < end;) {
      const {size, type, head} = header(v, p, end - p);
      boxes.push({type, start: p + head, end: p + size});
      p += size;
    }
    return boxes;
  }
  let movie;
  for (let p = 0; p < file.size;) {
    const h = header(await read(p, Math.min(16, file.size - p)), 0, file.size - p);
    if (h.type === "moov") {
      if (h.size > 64 * 1024 * 1024) throw Error("MP4 索引过大");
      movie = await read(p + h.head, h.size - h.head);
      break;
    }
    p += h.size;
  }
  if (!movie) throw Error("找不到 MP4 索引，请选择完整的相机原始文件");
  const inside = b => children(movie, b.start, b.end);
  const get = (b, type) => b && inside(b).find(child => child.type === type);
  for (const track of inside({start: 0, end: movie.byteLength}).filter(b => b.type === "trak")) {
    const table = get(get(get(track, "mdia"), "minf"), "stbl");
    const desc = get(table, "stsd");
    if (!desc) continue;
    const entries = children(movie, desc.start + 8, desc.end);
    const gpmd = entries.findIndex(b => b.type === "gpmd") + 1;
    if (!gpmd) continue;
    const offsets = get(table, "co64") || get(table, "stco");
    const mapping = get(table, "stsc");
    const sizes = get(table, "stsz");
    if (!offsets || !mapping || !sizes) throw Error("遥测样本索引不完整");
    const int = p => movie.getUint32(p);
    const chunkCount = int(offsets.start + 4);
    const ruleCount = int(mapping.start + 4);
    const sampleCount = int(sizes.start + 8);
    const fixed = int(sizes.start + 4);
    const wide = offsets.type === "co64";
    if (!chunkCount || !ruleCount || chunkCount > sampleCount ||
        offsets.start + 8 + chunkCount * (wide ? 8 : 4) > offsets.end ||
        mapping.start + 8 + ruleCount * 12 > mapping.end ||
        (!fixed && sizes.start + 12 + sampleCount * 4 > sizes.end))
      throw Error("遥测样本表无效");

    const blobs = [];
    let rule = 0, sample = 0, total = 0;
    for (let chunk = 1; chunk <= chunkCount; chunk++) {
      while (rule + 1 < ruleCount && int(mapping.start + 8 + (rule + 1) * 12) <= chunk) rule++;
      const entry = mapping.start + 8 + rule * 12;
      const count = int(entry + 4);
      if (!count || sample + count > sampleCount || int(entry + 8) !== gpmd)
        throw Error("遥测样本分组无效");
      let length = 0;
      for (let i = 0; i < count; i++, sample++) length += fixed || int(sizes.start + 12 + sample * 4);
      const at = offsets.start + 8 + (chunk - 1) * (wide ? 8 : 4);
      const offset = wide ? Number(movie.getBigUint64(at)) : int(at);
      total += length;
      if (total > 64 * 1024 * 1024 || offset + length > file.size)
        throw Error("遥测数据过大或文件不完整");
      blobs.push(await file.slice(offset, offset + length).arrayBuffer());
    }
    if (sample !== sampleCount || !total) throw Error("遥测数据不完整");
    return new Uint8Array(await new Blob(blobs).arrayBuffer());
  }
  throw Error("没有 GoPro 遥测轨。请选择未经剪辑或转码的原始 MP4");
}
if (typeof module !== "undefined") module.exports = {readTelemetry};
