import { Directory, File, Paths } from 'expo-file-system';
import { Platform } from 'react-native';

const SAMPLE_PREFIX = 'sample:';
// Browsers have no app file system (expo-file-system is a stub on web): photos stay as the
// picker's blob:/data: URI, which lasts for the browser session only.
const WEB = Platform.OS === 'web';

function scansDir() {
  const dir = new Directory(Paths.document, 'scans');
  if (!dir.exists) dir.create({ intermediates: true });
  return dir;
}

/** Copy a camera/gallery photo from the temporary cache into permanent app storage. */
export async function persistImage(uri: string, id: string): Promise<string> {
  if (uri.startsWith(SAMPLE_PREFIX) || WEB) return uri;
  const ext = uri.split('?')[0].split('.').pop()?.toLowerCase() || 'jpg';
  const dest = new File(scansDir(), `${id}.${ext}`);
  if (dest.exists) dest.delete();
  await new File(uri).copy(dest);
  return dest.uri;
}

export function deleteImage(uri: string) {
  if (uri.startsWith(SAMPLE_PREFIX)) return;
  if (WEB) {
    if (uri.startsWith('blob:')) URL.revokeObjectURL(uri);
    return;
  }
  try {
    const file = new File(uri);
    if (file.exists) file.delete();
  } catch {
    // already gone
  }
}

export const isSample = (uri: string) => uri.startsWith(SAMPLE_PREFIX);
export const sampleName = (uri: string) => uri.slice(SAMPLE_PREFIX.length);
