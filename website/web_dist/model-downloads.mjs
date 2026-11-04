// Download only the original checkpoint matching the currently loaded policy.
// Archive paths are restricted to bundled, same-origin model downloads.
export function createModelDownloads(readManifest) {
  let pending = null;
  async function catalog() {
    if (!pending) pending = Promise.resolve().then(readManifest).then(data => {
      if (data?.format !== 'policy-manifolds-model-downloads-v1' || !data.models || typeof data.models !== 'object')
        throw new Error('Invalid model download catalog.');
      return data.models;
    }).catch(error => { pending = null; throw error; });
    return pending;
  }
  return {
    async forPolicy(environment, fingerprint) {
      if (!/^[a-f0-9]{64}$/.test(fingerprint || '')) return null;
      const models = await catalog();
      if (!Object.prototype.hasOwnProperty.call(models, environment)) return null;
      const item = models[environment];
      if (item?.checkpoint_sha256 !== fingerprint) return null;
      if (!/^downloads\/[A-Za-z0-9_-]+-[a-f0-9]{12}\.zip$/.test(item.file || '')
          || item.filename !== item.file.slice('downloads/'.length)
          || !/^[a-f0-9]{64}$/.test(item.bundle_sha256 || '')
          || !Number.isSafeInteger(item.bytes) || item.bytes <= 0)
        throw new Error('Invalid model download entry.');
      return item;
    },
  };
}
